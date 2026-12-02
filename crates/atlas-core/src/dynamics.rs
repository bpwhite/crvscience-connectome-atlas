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

//! Delay-coupled Kuramoto phase-oscillator network dynamics, metastability,
//! and Structure–Function Coupling (`r(SC, FC)`) in 100% safe Rust.

use crate::model::ConnectomeAtlas;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::f64::consts::TAU;

const DEFAULT_KAPPA_SWEEP: [f64; 5] = [0.25, 0.75, 1.5, 2.5, 4.0];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KuramotoKappaPoint {
    pub kappa: f64,
    pub mean_synchrony_r: f64,
    pub metastability_sd_r: f64,
    pub structure_function_r: f64,
    pub mean_phase_locking: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NodeDynamicsProfile {
    pub region_id: String,
    pub intrinsic_freq_hz: f64,
    pub mean_phase_locking: f64,
    pub sc_fc_local_coupling: f64,
    pub mean_axonal_delay_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KuramotoDynamicsReport {
    pub preset_id: String,
    pub active_nodes: usize,
    pub active_edges: usize,
    pub conduction_velocity_m_s: f64,
    pub active_kappa: f64,
    pub dt_ms: f64,
    pub total_steps: usize,
    pub mean_synchrony_r: f64,
    pub metastability_sd_r: f64,
    pub structure_function_r: f64,
    pub optimal_metastability_kappa: f64,
    pub peak_metastability_sd_r: f64,
    pub kappa_sweep: Vec<KuramotoKappaPoint>,
    pub node_profiles: Vec<NodeDynamicsProfile>,
}

fn splitmix64(state: &mut u64) -> f64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    ((z >> 11) as f64) / ((1_u64 << 53) as f64)
}

fn pearson_r(xs: &[f64], ys: &[f64]) -> f64 {
    let n = xs.len().min(ys.len());
    if n < 2 {
        return 0.0;
    }
    let mx = xs[..n].iter().sum::<f64>() / (n as f64);
    let my = ys[..n].iter().sum::<f64>() / (n as f64);
    let mut num = 0.0_f64;
    let mut dx2 = 0.0_f64;
    let mut dy2 = 0.0_f64;
    for i in 0..n {
        let a = xs[i] - mx;
        let b = ys[i] - my;
        num += a * b;
        dx2 += a * a;
        dy2 += b * b;
    }
    let den = (dx2 * dy2).sqrt();
    if den > 1e-12 {
        (num / den).clamp(-1.0, 1.0)
    } else {
        0.0
    }
}

struct PreparedNetwork {
    active_indices: Vec<usize>,
    sym_w: Vec<Vec<f64>>,
    delay_steps: Vec<Vec<usize>>,
    mean_delay_ms: Vec<f64>,
    omega_rad_s: Vec<f64>,
    init_theta: Vec<f64>,
    active_edges: usize,
}

fn prepare_kuramoto_network(
    atlas: &ConnectomeAtlas,
    min_weight: f64,
    dt_s: f64,
    seed: u64,
) -> PreparedNetwork {
    let n_all = atlas.regions.len();
    let mut active_indices = Vec::new();
    let mut global_to_local = vec![None; n_all];
    for (i, r) in atlas.regions.iter().enumerate() {
        if !atlas.ablated_regions.contains(&r.id) {
            global_to_local[i] = Some(active_indices.len());
            active_indices.push(i);
        }
    }
    let m = active_indices.len();
    let mut id_map = HashMap::with_capacity(n_all);
    for (i, r) in atlas.regions.iter().enumerate() {
        id_map.insert(r.id.as_str(), i);
    }

    let vel_mm_s = (atlas.conduction_velocity_m_s.max(0.5)) * 1000.0;
    let mut sym_w = vec![vec![0.0_f64; m]; m];
    let mut delay_steps = vec![vec![0_usize; m]; m];
    let mut active_edges = 0_usize;

    for e in &atlas.edges {
        if !atlas.is_edge_intact(e, min_weight) {
            continue;
        }
        let (Some(&gu), Some(&gv)) = (id_map.get(e.source.as_str()), id_map.get(e.target.as_str())) else {
            continue;
        };
        let (Some(u), Some(v)) = (global_to_local[gu], global_to_local[gv]) else {
            continue;
        };
        if u == v {
            continue;
        }
        active_edges += 1;
        let a = atlas.regions[gu].coord;
        let b = atlas.regions[gv].coord;
        let dist_mm = ((f64::from(b[0] - a[0]).powi(2)
            + f64::from(b[1] - a[1]).powi(2)
            + f64::from(b[2] - a[2]).powi(2))
            .sqrt()
            * 1.15)
            .max(2.0);
        let tau_s = dist_mm / vel_mm_s;
        let d_step = ((tau_s / dt_s).round() as usize).clamp(1, 32);
        if e.weight > sym_w[u][v] {
            sym_w[u][v] = e.weight;
            sym_w[v][u] = e.weight;
            delay_steps[u][v] = d_step;
            delay_steps[v][u] = d_step;
        }
    }

    let mut mean_delay_ms = vec![0.0_f64; m];
    for u in 0..m {
        let mut sum_d = 0.0_f64;
        let mut cnt = 0_usize;
        for v in 0..m {
            if sym_w[u][v] > 0.0 {
                sum_d += (delay_steps[u][v] as f64) * dt_s * 1000.0;
                cnt += 1;
            }
        }
        if cnt > 0 {
            mean_delay_ms[u] = sum_d / (cnt as f64);
        }
    }

    let mut rng = seed ^ 0xA5A5_5A5A_1234_5678;
    let mut omega_rad_s = vec![0.0_f64; m];
    let mut init_theta = vec![0.0_f64; m];
    for i in 0..m {
        // Alpha-band carrier (10.0 Hz) with deterministic +/-1.6 Hz regional dispersion
        let u_freq = splitmix64(&mut rng) - 0.5;
        let freq_hz = 10.0 + 3.2 * u_freq;
        omega_rad_s[i] = TAU * freq_hz;
        init_theta[i] = TAU * splitmix64(&mut rng);
    }

    PreparedNetwork {
        active_indices,
        sym_w,
        delay_steps,
        mean_delay_ms,
        omega_rad_s,
        init_theta,
        active_edges,
    }
}

struct TrajectoryMetrics {
    mean_r: f64,
    sd_r: f64,
    sc_fc_r: f64,
    mean_plv: f64,
    node_plv: Vec<f64>,
    node_sc_fc: Vec<f64>,
}

fn simulate_kuramoto_trajectory(
    net: &PreparedNetwork,
    kappa: f64,
    dt_s: f64,
    total_steps: usize,
) -> TrajectoryMetrics {
    let m = net.active_indices.len();
    if m < 2 {
        return TrajectoryMetrics {
            mean_r: 0.0,
            sd_r: 0.0,
            sc_fc_r: 0.0,
            mean_plv: 0.0,
            node_plv: vec![0.0; m],
            node_sc_fc: vec![0.0; m],
        };
    }

    let steps = total_steps.max(120);
    let burn_in = steps / 3;
    let eval_steps = (steps - burn_in).max(1);
    let ring_len = 40_usize;

    // Normalize coupling by mean nodal strength so kappa=1.0 is comparably scaled across presets
    let total_w: f64 = (0..m)
        .map(|i| net.sym_w[i].iter().sum::<f64>())
        .sum::<f64>();
    let mean_strength = (total_w / (m as f64)).max(0.25);
    let k_eff = (kappa * TAU) / mean_strength;

    let mut ring = vec![net.init_theta.clone(); ring_len];
    let mut theta = net.init_theta.clone();
    let mut head = 0_usize;

    let mut r_samples = Vec::with_capacity(eval_steps);
    let mut cos_accum = vec![vec![0.0_f64; m]; m];
    let mut sin_accum = vec![vec![0.0_f64; m]; m];

    for step in 0..steps {
        let mut dtheta = vec![0.0_f64; m];
        for i in 0..m {
            let mut sum_coup = 0.0_f64;
            let th_i = theta[i];
            for j in 0..m {
                let w = net.sym_w[i][j];
                if w > 0.0 {
                    let lag = net.delay_steps[i][j].min(ring_len - 1);
                    let slot = (head + ring_len - lag) % ring_len;
                    let th_j_delayed = ring[slot][j];
                    sum_coup += w * (th_j_delayed - th_i).sin();
                }
            }
            dtheta[i] = net.omega_rad_s[i] + k_eff * sum_coup;
        }

        // RK2 midpoint refinement
        let mut mid = vec![0.0_f64; m];
        for i in 0..m {
            mid[i] = theta[i] + 0.5 * dt_s * dtheta[i];
        }
        for i in 0..m {
            let mut sum_coup = 0.0_f64;
            let th_i = mid[i];
            for j in 0..m {
                let w = net.sym_w[i][j];
                if w > 0.0 {
                    let lag = net.delay_steps[i][j].min(ring_len - 1);
                    let slot = (head + ring_len - lag) % ring_len;
                    let th_j_delayed = ring[slot][j];
                    sum_coup += w * (th_j_delayed - th_i).sin();
                }
            }
            let rate = net.omega_rad_s[i] + k_eff * sum_coup;
            theta[i] = (theta[i] + dt_s * rate).rem_euclid(TAU);
        }

        head = (head + 1) % ring_len;
        ring[head].copy_from_slice(&theta);

        if step >= burn_in {
            let mut re = 0.0_f64;
            let mut im = 0.0_f64;
            for &th in &theta {
                re += th.cos();
                im += th.sin();
            }
            let r_t = ((re * re + im * im).sqrt()) / (m as f64);
            r_samples.push(r_t);

            for i in 0..m {
                for j in (i + 1)..m {
                    let diff = theta[i] - theta[j];
                    cos_accum[i][j] += diff.cos();
                    sin_accum[i][j] += diff.sin();
                }
            }
        }
    }

    let mean_r = r_samples.iter().sum::<f64>() / (r_samples.len() as f64);
    let var_r = r_samples
        .iter()
        .map(|&r| {
            let d = r - mean_r;
            d * d
        })
        .sum::<f64>()
        / (r_samples.len() as f64);
    let sd_r = var_r.sqrt();

    let inv_eval = 1.0 / (eval_steps as f64);
    let mut fc_mat = vec![vec![0.0_f64; m]; m];
    let mut plv_mat = vec![vec![0.0_f64; m]; m];
    let mut sc_vec = Vec::with_capacity((m * (m - 1)) / 2);
    let mut fc_vec = Vec::with_capacity((m * (m - 1)) / 2);
    let mut plv_sum = 0.0_f64;
    let mut pair_cnt = 0_usize;

    for i in 0..m {
        for j in (i + 1)..m {
            let c = cos_accum[i][j] * inv_eval;
            let s = sin_accum[i][j] * inv_eval;
            let plv = (c * c + s * s).sqrt();
            fc_mat[i][j] = c;
            fc_mat[j][i] = c;
            plv_mat[i][j] = plv;
            plv_mat[j][i] = plv;
            sc_vec.push(net.sym_w[i][j]);
            fc_vec.push(c);
            plv_sum += plv;
            pair_cnt += 1;
        }
    }

    let sc_fc_r = pearson_r(&sc_vec, &fc_vec);
    let mean_plv = if pair_cnt > 0 {
        plv_sum / (pair_cnt as f64)
    } else {
        0.0
    };

    let mut node_plv = vec![0.0_f64; m];
    let mut node_sc_fc = vec![0.0_f64; m];
    for i in 0..m {
        let mut p_s = 0.0_f64;
        let mut sc_row = Vec::with_capacity(m - 1);
        let mut fc_row = Vec::with_capacity(m - 1);
        for j in 0..m {
            if i != j {
                p_s += plv_mat[i][j];
                sc_row.push(net.sym_w[i][j]);
                fc_row.push(fc_mat[i][j]);
            }
        }
        node_plv[i] = p_s / ((m - 1) as f64);
        node_sc_fc[i] = pearson_r(&sc_row, &fc_row);
    }

    TrajectoryMetrics {
        mean_r,
        sd_r,
        sc_fc_r,
        mean_plv,
        node_plv,
        node_sc_fc,
    }
}

impl ConnectomeAtlas {
    /// Simulates delay-coupled Kuramoto phase-oscillator dynamics across intact structural pathways
    /// and sweeps coupling gain `kappa` to quantify global synchrony `R`, metastability `SD(R)`,
    /// and Structure–Function coupling `r(SC, FC)`.
    pub fn compute_kuramoto_dynamics(
        &self,
        min_weight: f64,
        kappa: f64,
        steps: usize,
        seed: u64,
    ) -> KuramotoDynamicsReport {
        let dt_ms = 2.0_f64;
        let dt_s = dt_ms / 1000.0;
        let total_steps = steps.clamp(120, 2000);
        let net = prepare_kuramoto_network(self, min_weight, dt_s, seed);
        let active_traj = simulate_kuramoto_trajectory(&net, kappa.max(0.05), dt_s, total_steps);

        let mut sweep = Vec::with_capacity(DEFAULT_KAPPA_SWEEP.len());
        let mut opt_kappa = kappa;
        let mut peak_meta = -1.0_f64;
        for &k in &DEFAULT_KAPPA_SWEEP {
            let tr = simulate_kuramoto_trajectory(&net, k, dt_s, total_steps);
            if tr.sd_r > peak_meta {
                peak_meta = tr.sd_r;
                opt_kappa = k;
            }
            sweep.push(KuramotoKappaPoint {
                kappa: k,
                mean_synchrony_r: (tr.mean_r * 10000.0).round() / 10000.0,
                metastability_sd_r: (tr.sd_r * 10000.0).round() / 10000.0,
                structure_function_r: (tr.sc_fc_r * 10000.0).round() / 10000.0,
                mean_phase_locking: (tr.mean_plv * 10000.0).round() / 10000.0,
            });
        }

        let mut node_profiles = Vec::with_capacity(net.active_indices.len());
        for (local_i, &global_i) in net.active_indices.iter().enumerate() {
            node_profiles.push(NodeDynamicsProfile {
                region_id: self.regions[global_i].id.clone(),
                intrinsic_freq_hz: ((net.omega_rad_s[local_i] / TAU) * 1000.0).round() / 1000.0,
                mean_phase_locking: (active_traj.node_plv[local_i] * 10000.0).round() / 10000.0,
                sc_fc_local_coupling: (active_traj.node_sc_fc[local_i] * 10000.0).round()
                    / 10000.0,
                mean_axonal_delay_ms: (net.mean_delay_ms[local_i] * 100.0).round() / 100.0,
            });
        }

        KuramotoDynamicsReport {
            preset_id: self.id.clone(),
            active_nodes: net.active_indices.len(),
            active_edges: net.active_edges,
            conduction_velocity_m_s: self.conduction_velocity_m_s,
            active_kappa: kappa,
            dt_ms,
            total_steps,
            mean_synchrony_r: (active_traj.mean_r * 10000.0).round() / 10000.0,
            metastability_sd_r: (active_traj.sd_r * 10000.0).round() / 10000.0,
            structure_function_r: (active_traj.sc_fc_r * 10000.0).round() / 10000.0,
            optimal_metastability_kappa: opt_kappa,
            peak_metastability_sd_r: (peak_meta.max(0.0) * 10000.0).round() / 10000.0,
            kappa_sweep: sweep,
            node_profiles,
        }
    }
}

impl KuramotoDynamicsReport {
    pub fn to_json_pretty(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }

    pub fn to_csv(&self) -> String {
        let mut out = String::from(
            "preset_id,region_id,intrinsic_freq_hz,mean_phase_locking,sc_fc_local_coupling,mean_axonal_delay_ms\n",
        );
        for p in &self.node_profiles {
            out.push_str(&format!(
                "{},{},{:.3},{:.4},{:.4},{:.2}\n",
                self.preset_id,
                p.region_id,
                p.intrinsic_freq_hz,
                p.mean_phase_locking,
                p.sc_fc_local_coupling,
                p.mean_axonal_delay_ms
            ));
        }
        out
    }

    pub fn to_table(&self) -> String {
        let mut out = format!(
            "=== Kuramoto Phase-Oscillator Dynamics ({}) ===\n",
            self.preset_id
        );
        out.push_str(&format!(
            "Nodes: {} | Edges: {} | Velocity: {:.1} m/s | Active kappa: {:.2}\n",
            self.active_nodes, self.active_edges, self.conduction_velocity_m_s, self.active_kappa
        ));
        out.push_str(&format!(
            "Mean Synchrony R: {:.4} | Metastability SD(R): {:.4} | r(SC, FC): {:+.4} | Peak kappa*: {:.2} (SD={:.4})\n",
            self.mean_synchrony_r,
            self.metastability_sd_r,
            self.structure_function_r,
            self.optimal_metastability_kappa,
            self.peak_metastability_sd_r
        ));
        out.push_str("kappa | Mean R | Meta SD(R) | r(SC,FC) | Mean PLV\n");
        out.push_str("------+--------+------------+----------+---------\n");
        for pt in &self.kappa_sweep {
            out.push_str(&format!(
                "{:>5.2} | {:>6.4} | {:>10.4} | {:>+8.4} | {:>8.4}\n",
                pt.kappa,
                pt.mean_synchrony_r,
                pt.metastability_sd_r,
                pt.structure_function_r,
                pt.mean_phase_locking
            ));
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::presets::human_mni152_atlas;

    #[test]
    fn kuramoto_synchrony_rises_with_coupling_and_tracks_metastability() {
        let atlas = human_mni152_atlas();
        let rep = atlas.compute_kuramoto_dynamics(0.0, 1.5, 360, 1337);
        assert_eq!(rep.active_nodes, atlas.regions.len());
        assert_eq!(rep.kappa_sweep.len(), DEFAULT_KAPPA_SWEEP.len());
        let low = &rep.kappa_sweep[0];
        let high = &rep.kappa_sweep[rep.kappa_sweep.len() - 1];
        assert!(
            high.mean_phase_locking > low.mean_phase_locking,
            "High coupling PLV ({:.4}) must exceed low coupling PLV ({:.4})",
            high.mean_phase_locking,
            low.mean_phase_locking
        );
        assert!(rep.peak_metastability_sd_r > 0.0);
        assert!(rep.structure_function_r.is_finite());
    }

    #[test]
    fn kuramoto_lesion_alters_dynamics_and_exports_csv_json() {
        let intact = human_mni152_atlas();
        let rep_intact = intact.compute_kuramoto_dynamics(0.0, 1.5, 300, 1337);

        let mut lesioned = intact.clone();
        let r0 = intact.regions[0].id.clone();
        let r1 = intact.regions[1].id.clone();
        lesioned.toggle_region_ablation(&r0);
        lesioned.toggle_region_ablation(&r1);
        let rep_lesion = lesioned.compute_kuramoto_dynamics(0.0, 1.5, 300, 1337);
        assert_eq!(rep_lesion.active_nodes, intact.regions.len() - 2);
        assert_ne!(
            rep_intact.mean_synchrony_r.to_bits(),
            rep_lesion.mean_synchrony_r.to_bits()
        );

        let csv = rep_intact.to_csv();
        assert!(csv.starts_with("preset_id,region_id,intrinsic_freq_hz,"));
        assert_eq!(csv.lines().count(), intact.regions.len() + 1);
        let json = rep_intact.to_json_pretty().expect("serialize kuramoto");
        let parsed: KuramotoDynamicsReport =
            serde_json::from_str(&json).expect("deserialize kuramoto");
        assert_eq!(parsed.node_profiles.len(), intact.regions.len());
    }

    #[test]
    fn kuramoto_dynamics_is_deterministic_across_runs() {
        let atlas = human_mni152_atlas();
        let a = atlas.compute_kuramoto_dynamics(0.0, 1.5, 240, 2026);
        let b = atlas.compute_kuramoto_dynamics(0.0, 1.5, 240, 2026);
        assert!((a.mean_synchrony_r - b.mean_synchrony_r).abs() < 1e-9);
        assert!((a.metastability_sd_r - b.metastability_sd_r).abs() < 1e-9);
        assert!((a.structure_function_r - b.structure_function_r).abs() < 1e-9);
    }
}
