// Copyright (C) 2026 CRV Science Network (https://crvscience.com)
//
// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License
// along with this program.  If not, see <https://gnu.org>.

//! Network Communication Spectrum: Greedy Geometric Navigation (Seguin et al. 2018),
//! Search Information (Rosvall et al. 2005; Goñi et al. 2014), and Analytical Mean First
//! Passage Time / Diffusion Efficiency (`MFPT`, `E_diff`; Goñi et al. 2013) in 100% safe Rust.

use crate::model::ConnectomeAtlas;
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NodeCommunicationProfile {
    pub region_id: String,
    pub nav_success_out: f64,
    pub mean_si_out_bits: f64,
    pub mean_si_in_bits: f64,
    pub send_receive_asymmetry: f64,
    pub mean_mfpt_in_steps: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CommunicationProfileReport {
    pub preset_id: String,
    pub active_nodes: usize,
    pub active_edges: usize,
    pub global_routing_efficiency: f64,
    pub navigation_success_ratio: f64,
    pub navigation_efficiency: f64,
    pub nav_to_routing_efficiency_ratio: f64,
    pub mean_navigation_stretch: f64,
    pub mean_search_information_bits: f64,
    pub diffusion_efficiency: f64,
    pub mean_mfpt_steps: f64,
    pub node_profiles: Vec<NodeCommunicationProfile>,
}

#[derive(Copy, Clone, Debug)]
struct HeapState {
    cost: f64,
    node: usize,
}

impl PartialEq for HeapState {
    fn eq(&self, other: &Self) -> bool {
        self.node == other.node && self.cost.to_bits() == other.cost.to_bits()
    }
}

impl Eq for HeapState {}

impl Ord for HeapState {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .cost
            .total_cmp(&self.cost)
            .then_with(|| self.node.cmp(&other.node))
    }
}

impl PartialOrd for HeapState {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Solves `A^-1` for a dense `n x n` matrix via Gauss-Jordan elimination with partial pivoting.
fn invert_dense_matrix(mut a: Vec<Vec<f64>>) -> Option<Vec<Vec<f64>>> {
    let n = a.len();
    if n == 0 {
        return Some(Vec::new());
    }
    let mut inv = vec![vec![0.0_f64; n]; n];
    for (i, row) in inv.iter_mut().enumerate() {
        row[i] = 1.0;
    }

    for col in 0..n {
        let mut pivot_row = col;
        let mut pivot_abs = a[col][col].abs();
        for (r, row) in a.iter().enumerate().skip(col + 1) {
            let v = row[col].abs();
            if v > pivot_abs {
                pivot_abs = v;
                pivot_row = r;
            }
        }
        if pivot_abs < 1e-12 || !pivot_abs.is_finite() {
            return None;
        }
        if pivot_row != col {
            a.swap(col, pivot_row);
            inv.swap(col, pivot_row);
        }
        let diag = a[col][col];
        for j in 0..n {
            a[col][j] /= diag;
            inv[col][j] /= diag;
        }
        for r in 0..n {
            if r == col {
                continue;
            }
            let factor = a[r][col];
            if factor.abs() > 0.0 {
                for j in 0..n {
                    a[r][j] -= factor * a[col][j];
                    inv[r][j] -= factor * inv[col][j];
                }
            }
        }
    }
    Some(inv)
}

fn euclid3(a: [f32; 3], b: [f32; 3]) -> f64 {
    let dx = f64::from(a[0] - b[0]);
    let dy = f64::from(a[1] - b[1]);
    let dz = f64::from(a[2] - b[2]);
    (dx * dx + dy * dy + dz * dz).sqrt()
}

impl ConnectomeAtlas {
    /// Computes Greedy Geometric Navigation, Rosvall/Goñi Search Information (`SI`),
    /// and analytical Mean First Passage Time (`MFPT`) / Diffusion Efficiency (`E_diff`).
    pub fn compute_communication_profile(&self, min_weight: f64) -> CommunicationProfileReport {
        let n_all = self.regions.len();
        let mut active_indices = Vec::new();
        let mut global_to_local = vec![None; n_all];
        for (i, r) in self.regions.iter().enumerate() {
            if !self.ablated_regions.contains(&r.id) {
                global_to_local[i] = Some(active_indices.len());
                active_indices.push(i);
            }
        }
        let m = active_indices.len();
        let mut id_map = HashMap::with_capacity(n_all);
        for (i, r) in self.regions.iter().enumerate() {
            id_map.insert(r.id.as_str(), i);
        }

        let mut sym_w = vec![vec![0.0_f64; m]; m];
        let mut active_edges = 0_usize;
        for e in &self.edges {
            if !self.is_edge_intact(e, min_weight) {
                continue;
            }
            let (Some(&gu), Some(&gv)) = (
                id_map.get(e.source.as_str()),
                id_map.get(e.target.as_str()),
            ) else {
                continue;
            };
            let (Some(u), Some(v)) = (global_to_local[gu], global_to_local[gv]) else {
                continue;
            };
            if u == v {
                continue;
            }
            active_edges += 1;
            let w = e.weight.max(1e-6);
            if w > sym_w[u][v] {
                sym_w[u][v] = w;
                sym_w[v][u] = w;
            }
        }

        if m < 2 {
            return CommunicationProfileReport {
                preset_id: self.id.clone(),
                active_nodes: m,
                active_edges,
                global_routing_efficiency: 0.0,
                navigation_success_ratio: 0.0,
                navigation_efficiency: 0.0,
                nav_to_routing_efficiency_ratio: 0.0,
                mean_navigation_stretch: 1.0,
                mean_search_information_bits: 0.0,
                diffusion_efficiency: 0.0,
                mean_mfpt_steps: 0.0,
                node_profiles: Vec::new(),
            };
        }

        // Adjacency list & strengths for weighted Dijkstra and transition matrix P
        let mut adj: Vec<Vec<(usize, f64)>> = vec![Vec::new(); m];
        let mut strength = vec![0.0_f64; m];
        for u in 0..m {
            for (v, &w) in sym_w[u].iter().enumerate() {
                if w > 0.0 {
                    adj[u].push((v, w));
                    strength[u] += w;
                }
            }
        }

        let coords: Vec<[f32; 3]> = active_indices
            .iter()
            .map(|&gi| self.regions[gi].coord)
            .collect();

        // 1. All-pairs weighted Dijkstra (cost = 1/w) + Search Information SI[s][t]
        let mut sp_dist = vec![vec![f64::INFINITY; m]; m];
        let mut sp_prev: Vec<Vec<Option<usize>>> = vec![vec![None; m]; m];
        for s in 0..m {
            sp_dist[s][s] = 0.0;
            let mut heap = BinaryHeap::new();
            heap.push(HeapState { cost: 0.0, node: s });
            while let Some(HeapState { cost, node: u }) = heap.pop() {
                if cost > sp_dist[s][u] + 1e-12 {
                    continue;
                }
                for &(v, w) in &adj[u] {
                    let step_cost = 1.0 / w.max(1e-6);
                    let next_cost = cost + step_cost;
                    if next_cost + 1e-12 < sp_dist[s][v] {
                        sp_dist[s][v] = next_cost;
                        sp_prev[s][v] = Some(u);
                        heap.push(HeapState {
                            cost: next_cost,
                            node: v,
                        });
                    }
                }
            }
        }

        let total_pairs = (m * (m - 1)) as f64;
        let mut routing_eff_sum = 0.0_f64;
        let mut si_sum_all = 0.0_f64;
        let mut si_pairs = 0_usize;
        let mut node_si_out_sum = vec![0.0_f64; m];
        let mut node_si_out_cnt = vec![0_usize; m];
        let mut node_si_in_sum = vec![0.0_f64; m];
        let mut node_si_in_cnt = vec![0_usize; m];

        for s in 0..m {
            for t in 0..m {
                if s == t || !sp_dist[s][t].is_finite() || sp_dist[s][t] <= 0.0 {
                    continue;
                }
                routing_eff_sum += 1.0 / sp_dist[s][t];

                // Trace shortest path s -> t and accumulate SI = -sum log2(P[u][v])
                let mut cur = t;
                let mut si_bits = 0.0_f64;
                let mut valid_path = true;
                let mut guard = 0_usize;
                while cur != s {
                    guard += 1;
                    if guard > m {
                        valid_path = false;
                        break;
                    }
                    let Some(prev) = sp_prev[s][cur] else {
                        valid_path = false;
                        break;
                    };
                    let p_uv = if strength[prev] > 1e-12 {
                        (sym_w[prev][cur] / strength[prev]).clamp(1e-12, 1.0)
                    } else {
                        1e-12
                    };
                    si_bits -= p_uv.log2();
                    cur = prev;
                }
                if valid_path && si_bits.is_finite() {
                    si_sum_all += si_bits;
                    si_pairs += 1;
                    node_si_out_sum[s] += si_bits;
                    node_si_out_cnt[s] += 1;
                    node_si_in_sum[t] += si_bits;
                    node_si_in_cnt[t] += 1;
                }
            }
        }
        let global_routing_efficiency = routing_eff_sum / total_pairs;
        let mean_search_information_bits = if si_pairs > 0 {
            si_sum_all / (si_pairs as f64)
        } else {
            0.0
        };

        // 2. Greedy Geometric Navigation (Seguin et al. 2018)
        let mut nav_success_count = 0_usize;
        let mut nav_eff_sum = 0.0_f64;
        let mut stretch_sum = 0.0_f64;
        let mut node_nav_success = vec![0_usize; m];

        for s in 0..m {
            for t in 0..m {
                if s == t {
                    continue;
                }
                let mut cur = s;
                let mut visited = vec![false; m];
                visited[cur] = true;
                let mut path_cost = 0.0_f64;
                let mut reached = false;
                for _ in 0..m {
                    if cur == t {
                        reached = true;
                        break;
                    }
                    let mut best_next: Option<(usize, f64, f64)> = None;
                    for &(nbr, w) in &adj[cur] {
                        if visited[nbr] {
                            continue;
                        }
                        let d_euclid = euclid3(coords[nbr], coords[t]);
                        let better = match best_next {
                            None => true,
                            Some((_, best_d, _)) => d_euclid < best_d,
                        };
                        if better {
                            best_next = Some((nbr, d_euclid, w));
                        }
                    }
                    let Some((next_node, _, w)) = best_next else {
                        break;
                    };
                    path_cost += 1.0 / w.max(1e-6);
                    visited[next_node] = true;
                    cur = next_node;
                    if cur == t {
                        reached = true;
                        break;
                    }
                }
                if reached && path_cost > 0.0 {
                    nav_success_count += 1;
                    node_nav_success[s] += 1;
                    nav_eff_sum += 1.0 / path_cost;
                    if sp_dist[s][t].is_finite() && sp_dist[s][t] > 1e-12 {
                        stretch_sum += (path_cost / sp_dist[s][t]).max(1.0);
                    }
                }
            }
        }
        let navigation_success_ratio = (nav_success_count as f64) / total_pairs;
        let navigation_efficiency = nav_eff_sum / total_pairs;
        let nav_to_routing_efficiency_ratio = if global_routing_efficiency > 1e-12 {
            (navigation_efficiency / global_routing_efficiency).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let mean_navigation_stretch = if nav_success_count > 0 {
            stretch_sum / (nav_success_count as f64)
        } else {
            1.0
        };

        // 3. Analytical Mean First Passage Time (MFPT) & Diffusion Efficiency (per connected component)
        let mut comp_id = vec![None; m];
        let mut components: Vec<Vec<usize>> = Vec::new();
        for start in 0..m {
            if comp_id[start].is_some() {
                continue;
            }
            let cid = components.len();
            let mut stack = vec![start];
            let mut members = Vec::new();
            comp_id[start] = Some(cid);
            while let Some(u) = stack.pop() {
                members.push(u);
                for &(v, _) in &adj[u] {
                    if comp_id[v].is_none() {
                        comp_id[v] = Some(cid);
                        stack.push(v);
                    }
                }
            }
            components.push(members);
        }

        let mut diff_eff_sum = 0.0_f64;
        let mut mfpt_sum_all = 0.0_f64;
        let mut mfpt_pairs = 0_usize;
        let mut node_mfpt_in_sum = vec![0.0_f64; m];
        let mut node_mfpt_in_cnt = vec![0_usize; m];

        for members in &components {
            let k = members.len();
            if k < 2 {
                continue;
            }
            let total_s: f64 = members.iter().map(|&u| strength[u]).sum();
            if total_s <= 1e-12 {
                continue;
            }
            let pi: Vec<f64> = members.iter().map(|&u| strength[u] / total_s).collect();
            let mut mat = vec![vec![0.0_f64; k]; k];
            for (li, &u) in members.iter().enumerate() {
                for (lj, &v) in members.iter().enumerate() {
                    let p_uv = if strength[u] > 1e-12 {
                        sym_w[u][v] / strength[u]
                    } else {
                        0.0
                    };
                    let eye = if li == lj { 1.0 } else { 0.0 };
                    mat[li][lj] = eye - p_uv + pi[lj];
                }
            }
            if let Some(z) = invert_dense_matrix(mat) {
                for (li, &_u) in members.iter().enumerate() {
                    for (lj, &v) in members.iter().enumerate() {
                        if li == lj || pi[lj] <= 1e-12 {
                            continue;
                        }
                        let mfpt = ((z[lj][lj] - z[li][lj]) / pi[lj]).max(1.0);
                        if mfpt.is_finite() {
                            diff_eff_sum += 1.0 / mfpt;
                            mfpt_sum_all += mfpt;
                            mfpt_pairs += 1;
                            node_mfpt_in_sum[v] += mfpt;
                            node_mfpt_in_cnt[v] += 1;
                        }
                    }
                }
            }
        }
        let diffusion_efficiency = diff_eff_sum / total_pairs;
        let mean_mfpt_steps = if mfpt_pairs > 0 {
            mfpt_sum_all / (mfpt_pairs as f64)
        } else {
            0.0
        };

        let mut node_profiles = Vec::with_capacity(m);
        for u in 0..m {
            let si_out = if node_si_out_cnt[u] > 0 {
                node_si_out_sum[u] / (node_si_out_cnt[u] as f64)
            } else {
                0.0
            };
            let si_in = if node_si_in_cnt[u] > 0 {
                node_si_in_sum[u] / (node_si_in_cnt[u] as f64)
            } else {
                0.0
            };
            let mfpt_in = if node_mfpt_in_cnt[u] > 0 {
                node_mfpt_in_sum[u] / (node_mfpt_in_cnt[u] as f64)
            } else {
                0.0
            };
            node_profiles.push(NodeCommunicationProfile {
                region_id: self.regions[active_indices[u]].id.clone(),
                nav_success_out: (node_nav_success[u] as f64) / ((m - 1) as f64),
                mean_si_out_bits: si_out,
                mean_si_in_bits: si_in,
                // Positive => easier to send than receive (receiver has higher incoming search info)
                send_receive_asymmetry: si_in - si_out,
                mean_mfpt_in_steps: mfpt_in,
            });
        }
        node_profiles.sort_by(|a, b| {
            a.mean_mfpt_in_steps
                .total_cmp(&b.mean_mfpt_in_steps)
                .then_with(|| a.region_id.cmp(&b.region_id))
        });

        CommunicationProfileReport {
            preset_id: self.id.clone(),
            active_nodes: m,
            active_edges,
            global_routing_efficiency,
            navigation_success_ratio,
            navigation_efficiency,
            nav_to_routing_efficiency_ratio,
            mean_navigation_stretch,
            mean_search_information_bits,
            diffusion_efficiency,
            mean_mfpt_steps,
            node_profiles,
        }
    }
}

impl CommunicationProfileReport {
    pub fn to_json_pretty(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }

    pub fn to_csv(&self) -> String {
        let mut out = String::from(
            "preset_id,region_id,nav_success_out,mean_si_out_bits,mean_si_in_bits,send_receive_asymmetry,mean_mfpt_in_steps\n",
        );
        for p in &self.node_profiles {
            out.push_str(&format!(
                "{},{},{:.5},{:.5},{:.5},{:+.5},{:.4}\n",
                self.preset_id,
                p.region_id,
                p.nav_success_out,
                p.mean_si_out_bits,
                p.mean_si_in_bits,
                p.send_receive_asymmetry,
                p.mean_mfpt_in_steps
            ));
        }
        out
    }

    pub fn to_table(&self) -> String {
        let mut out = format!(
            "Network Communication Profile [{}] (N={}, E={})\n  Routing E_glob={:.4} | Greedy Navigation S_R={:.1}%, E_nav={:.4} ({:.1}% of E_glob, stretch={:.3}x)\n  Search Info <SI>={:.3} bits | Diffusion E_diff={:.4} | Mean MFPT={:.2} steps\n\n",
            self.preset_id,
            self.active_nodes,
            self.active_edges,
            self.global_routing_efficiency,
            self.navigation_success_ratio * 100.0,
            self.navigation_efficiency,
            self.nav_to_routing_efficiency_ratio * 100.0,
            self.mean_navigation_stretch,
            self.mean_search_information_bits,
            self.diffusion_efficiency,
            self.mean_mfpt_steps
        );
        out.push_str(&format!(
            "{:<24} {:>8} {:>9} {:>9} {:>9} {:>10}\n",
            "Region", "Nav S_R", "SI_out", "SI_in", "SR_Asym", "MFPT_in"
        ));
        out.push_str(&"-".repeat(74));
        out.push('\n');
        for p in self.node_profiles.iter().take(12) {
            out.push_str(&format!(
                "{:<24} {:>7.1}% {:>9.3} {:>9.3} {:>+9.3} {:>10.2}\n",
                p.region_id,
                p.nav_success_out * 100.0,
                p.mean_si_out_bits,
                p.mean_si_in_bits,
                p.send_receive_asymmetry,
                p.mean_mfpt_in_steps
            ));
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use crate::presets::{all_presets, load_preset_by_id};

    #[test]
    fn communication_profile_all_four_presets_are_finite_and_bounded() {
        for atlas in all_presets() {
            let rep = atlas.compute_communication_profile(0.0);
            assert_eq!(rep.active_nodes, atlas.regions.len());
            assert!(rep.global_routing_efficiency > 0.0);
            assert!(
                rep.navigation_success_ratio > 0.0 && rep.navigation_success_ratio <= 1.0,
                "S_R out of bounds for {}: {}",
                atlas.id,
                rep.navigation_success_ratio
            );
            assert!(
                rep.nav_to_routing_efficiency_ratio >= 0.0
                    && rep.nav_to_routing_efficiency_ratio <= 1.0 + 1e-9
            );
            assert!(rep.mean_navigation_stretch >= 1.0 - 1e-9);
            assert!(rep.mean_search_information_bits > 0.0);
            assert!(rep.diffusion_efficiency > 0.0);
            assert!(rep.mean_mfpt_steps >= 1.0);
            assert_eq!(rep.node_profiles.len(), atlas.regions.len());
        }
    }

    #[test]
    fn communication_profile_exports_json_csv_and_table() {
        let atlas = load_preset_by_id("human_mni152").expect("human preset");
        let rep = atlas.compute_communication_profile(0.0);
        let json = rep.to_json_pretty().expect("json");
        assert!(json.contains("\"navigation_success_ratio\""));
        assert!(json.contains("\"mean_search_information_bits\""));
        let csv = rep.to_csv();
        assert_eq!(csv.lines().count(), atlas.regions.len() + 1);
        let tbl = rep.to_table();
        assert!(tbl.contains("Network Communication Profile"));
    }
}
