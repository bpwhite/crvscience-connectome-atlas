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

use crate::model::ConnectomeAtlas;
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::collections::{BinaryHeap, BTreeMap, HashMap};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NodeTopologyMetrics {
    pub region_id: String,
    pub degree_total: usize,
    pub strength_in: f64,
    pub strength_out: f64,
    pub strength_total: f64,
    pub participation_coeff: f64,
    pub clustering_coeff: f64,
    pub betweenness_centrality: f64,
    pub communicability_centrality: f64,
    pub mean_conduction_delay_ms: f64,
    pub is_rich_club_hub: bool,
    pub ablated: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AtlasSummaryMetrics {
    pub active_nodes: usize,
    pub total_nodes: usize,
    pub active_edges: usize,
    pub total_edges: usize,
    pub global_efficiency: f64,
    pub characteristic_path_length: f64,
    pub mean_clustering: f64,
    pub rich_club_coeff_top_quartile: f64,
    pub mean_communicability: f64,
    pub mean_conduction_delay_ms: f64,
    pub connected_components: usize,
    pub node_metrics: Vec<NodeTopologyMetrics>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PathResult {
    pub source: String,
    pub target: String,
    pub hops: Vec<String>,
    pub total_distance_cost: f64,
    pub bottleneck_weight: f64,
    pub arc_length_mm: f64,
    pub conduction_latency_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LesionDeltaReport {
    pub intact_efficiency: f64,
    pub lesioned_efficiency: f64,
    pub efficiency_retention_pct: f64,
    pub intact_components: usize,
    pub lesioned_components: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TopologyDigestEntry {
    pub preset_id: String,
    pub organism: String,
    pub active_nodes: usize,
    pub active_edges: usize,
    pub connected_components: usize,
    pub global_efficiency: f64,
    pub mean_clustering_coeff: f64,
    pub characteristic_path_length: f64,
    pub small_world_sigma: f64,
    pub rich_club_coeff: f64,
    pub rich_club_normalized: f64,
    pub modularity_q: f64,
    pub community_count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ComparativeTopologyDigest {
    pub min_weight: f64,
    pub seed: u64,
    pub entries: Vec<TopologyDigestEntry>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AttackStrategy {
    TargetedDegree,
    TargetedBetweenness,
    TargetedRichClub,
    RandomFailure,
}

impl AttackStrategy {
    pub const ALL: [Self; 4] = [
        Self::TargetedDegree,
        Self::TargetedBetweenness,
        Self::TargetedRichClub,
        Self::RandomFailure,
    ];

    pub fn code(self) -> &'static str {
        match self {
            Self::TargetedDegree => "targeted_degree",
            Self::TargetedBetweenness => "targeted_betweenness",
            Self::TargetedRichClub => "targeted_rich_club",
            Self::RandomFailure => "random_failure",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::TargetedDegree => "Targeted Hub (Strength/Deg)",
            Self::TargetedBetweenness => "Targeted Bottleneck (Betweenness)",
            Self::TargetedRichClub => "Targeted Rich-Club Core",
            Self::RandomFailure => "Random Node Failure (MC Mean)",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AttackCurvePoint {
    pub removed_fraction: f64,
    pub removed_count: usize,
    pub efficiency_retention_pct: f64,
    pub lcc_fraction: f64,
    pub connected_components: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AttackStrategyCurve {
    pub strategy_code: String,
    pub strategy_label: String,
    pub robustness_auc: f64,
    pub collapse_50_pct_fraction: Option<f64>,
    pub points: Vec<AttackCurvePoint>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AttackRobustnessReport {
    pub preset_id: String,
    pub organism: String,
    pub intact_efficiency: f64,
    pub intact_nodes: usize,
    pub steps: usize,
    pub random_trials: usize,
    pub seed: u64,
    pub hub_vulnerability_index: f64,
    pub curves: Vec<AttackStrategyCurve>,
}

impl AttackRobustnessReport {
    pub fn to_json_pretty(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }

    pub fn to_csv(&self) -> String {
        let mut out = String::from(
            "preset_id,organism,strategy_code,strategy_label,removed_fraction,removed_count,efficiency_retention_pct,lcc_fraction,connected_components,robustness_auc,hub_vulnerability_index\n",
        );
        for c in &self.curves {
            for pt in &c.points {
                out.push_str(&format!(
                    "{},{},{},{},{:.4},{},{:.3},{:.4},{},{:.4},{:+.4}\n",
                    csv_escape_field(&self.preset_id),
                    csv_escape_field(&self.organism),
                    csv_escape_field(&c.strategy_code),
                    csv_escape_field(&c.strategy_label),
                    pt.removed_fraction,
                    pt.removed_count,
                    pt.efficiency_retention_pct,
                    pt.lcc_fraction,
                    pt.connected_components,
                    c.robustness_auc,
                    self.hub_vulnerability_index,
                ));
            }
        }
        out
    }
}

fn csv_escape_field(s: &str) -> String {
    if s.contains(',') || s.contains('"') || s.contains('\n') || s.contains('\r') {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_string()
    }
}

impl ComparativeTopologyDigest {
    pub fn to_json_pretty(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }

    pub fn to_csv(&self) -> String {
        let mut out = String::from(
            "preset_id,organism,active_nodes,active_edges,connected_components,global_efficiency,mean_clustering_coeff,characteristic_path_length,small_world_sigma,rich_club_coeff,rich_club_normalized,modularity_q,community_count\n",
        );
        for e in &self.entries {
            out.push_str(&format!(
                "{},{},{},{},{},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{}\n",
                csv_escape_field(&e.preset_id),
                csv_escape_field(&e.organism),
                e.active_nodes,
                e.active_edges,
                e.connected_components,
                e.global_efficiency,
                e.mean_clustering_coeff,
                e.characteristic_path_length,
                e.small_world_sigma,
                e.rich_club_coeff,
                e.rich_club_normalized,
                e.modularity_q,
                e.community_count,
            ));
        }
        out
    }
}

pub fn compute_comparative_topology_digest(
    atlases: &[ConnectomeAtlas],
    min_weight: f64,
    seed: u64,
) -> ComparativeTopologyDigest {
    let entries = atlases
        .iter()
        .map(|atlas| atlas.compute_topology_digest_entry(min_weight, seed))
        .collect();
    ComparativeTopologyDigest {
        min_weight,
        seed,
        entries,
    }
}

pub fn compute_all_presets_topology_digest(
    min_weight: f64,
    seed: u64,
) -> ComparativeTopologyDigest {
    let presets = crate::presets::all_presets();
    compute_comparative_topology_digest(&presets, min_weight, seed)
}

#[derive(Clone, Copy, Debug)]
struct State {
    cost: f64,
    node: usize,
}

impl PartialEq for State {
    fn eq(&self, other: &Self) -> bool {
        self.cost.total_cmp(&other.cost) == Ordering::Equal && self.node == other.node
    }
}
impl Eq for State {}

impl Ord for State {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .cost
            .total_cmp(&self.cost)
            .then_with(|| self.node.cmp(&other.node))
    }
}

impl PartialOrd for State {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl ConnectomeAtlas {
    pub fn compute_summary_metrics(&self, min_weight: f64) -> AtlasSummaryMetrics {
        let n = self.regions.len();
        let mut idx_of = HashMap::with_capacity(n);
        for (i, r) in self.regions.iter().enumerate() {
            idx_of.insert(r.id.as_str(), i);
        }

        let mut adj: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
        let mut undir_neighbors: Vec<BTreeMap<usize, f64>> = vec![BTreeMap::new(); n];
        let mut strength_in = vec![0.0_f64; n];
        let mut strength_out = vec![0.0_f64; n];
        let mut active_edges = 0_usize;

        for edge in &self.edges {
            if !self.is_edge_intact(edge, min_weight) {
                continue;
            }
            let (Some(&u), Some(&v)) = (idx_of.get(edge.source.as_str()), idx_of.get(edge.target.as_str())) else {
                continue;
            };
            if u == v || edge.weight <= 0.0 {
                continue;
            }
            active_edges += 1;
            adj[u].push((v, edge.weight));
            strength_out[u] += edge.weight;
            strength_in[v] += edge.weight;
            let entry_uv = undir_neighbors[u].entry(v).or_insert(0.0);
            *entry_uv = entry_uv.max(edge.weight);
            let entry_vu = undir_neighbors[v].entry(u).or_insert(0.0);
            *entry_vu = entry_vu.max(edge.weight);

            if !edge.directed {
                adj[v].push((u, edge.weight));
                strength_out[v] += edge.weight;
                strength_in[u] += edge.weight;
            }
        }

        // Connected components on intact nodes (undirected projection)
        let mut visited = vec![false; n];
        let mut components = 0_usize;
        let mut active_nodes = 0_usize;
        for i in 0..n {
            if self.ablated_regions.contains(&self.regions[i].id) {
                visited[i] = true;
                continue;
            }
            active_nodes += 1;
        }
        for i in 0..n {
            if visited[i] {
                continue;
            }
            components += 1;
            let mut stack = vec![i];
            visited[i] = true;
            while let Some(curr) = stack.pop() {
                for (&nbr, _) in &undir_neighbors[curr] {
                    if !visited[nbr] {
                        visited[nbr] = true;
                        stack.push(nbr);
                    }
                }
            }
        }

        // All-pairs weighted Dijkstra (cost = 1.0 / weight) + Brandes tied-path shortest-path betweenness
        let mut betweenness = vec![0.0_f64; n];
        let mut inv_dist_sum = 0.0_f64;
        let mut finite_dist_sum = 0.0_f64;
        let mut finite_pairs = 0_usize;

        for s in 0..n {
            if self.ablated_regions.contains(&self.regions[s].id) {
                continue;
            }
            let (dist, sigma, preds, order) = dijkstra_brandes_from(s, n, &adj);
            for t in 0..n {
                if s == t || self.ablated_regions.contains(&self.regions[t].id) {
                    continue;
                }
                let d = dist[t];
                if d.is_finite() && d > 0.0 {
                    inv_dist_sum += 1.0 / d;
                    finite_dist_sum += d;
                    finite_pairs += 1;
                }
            }
            let mut delta = vec![0.0_f64; n];
            for &w in order.iter().rev() {
                let coeff = (1.0 + delta[w]) / sigma[w].max(1.0);
                for &p in &preds[w] {
                    delta[p] += sigma[p] * coeff;
                }
                if w != s && !self.ablated_regions.contains(&self.regions[w].id) {
                    betweenness[w] += delta[w];
                }
            }
        }

        let norm_pairs = if active_nodes > 1 {
            (active_nodes * (active_nodes - 1)) as f64
        } else {
            1.0
        };
        let global_efficiency = inv_dist_sum / norm_pairs;
        let characteristic_path_length = if finite_pairs > 0 {
            finite_dist_sum / (finite_pairs as f64)
        } else {
            0.0
        };
        let betw_norm = if active_nodes > 2 {
            ((active_nodes - 1) * (active_nodes - 2)) as f64
        } else {
            1.0
        };

        // Degree & Rich-club threshold (top quartile degree among active nodes)
        let degrees: Vec<usize> = (0..n).map(|i| undir_neighbors[i].len()).collect();
        let mut sorted_deg: Vec<usize> = (0..n)
            .filter(|&i| !self.ablated_regions.contains(&self.regions[i].id))
            .map(|i| degrees[i])
            .collect();
        sorted_deg.sort_unstable();
        let rc_threshold = if sorted_deg.is_empty() {
            usize::MAX
        } else {
            sorted_deg[(sorted_deg.len() * 3) / 4].max(2)
        };

        let hub_indices: Vec<usize> = (0..n)
            .filter(|&i| !self.ablated_regions.contains(&self.regions[i].id) && degrees[i] >= rc_threshold)
            .collect();
        let rich_club_coeff_top_quartile = if hub_indices.len() > 1 {
            let mut internal_edges = 0_usize;
            for &u in &hub_indices {
                for &v in &hub_indices {
                    if u < v && undir_neighbors[u].contains_key(&v) {
                        internal_edges += 1;
                    }
                }
            }
            (2.0 * internal_edges as f64) / ((hub_indices.len() * (hub_indices.len() - 1)) as f64)
        } else {
            0.0
        };

        // Per-node clustering & participation coefficient
        let mut clustering_sum = 0.0_f64;
        let mut node_metrics = Vec::with_capacity(n);
        for i in 0..n {
            let ablated = self.ablated_regions.contains(&self.regions[i].id);
            let nbrs: Vec<usize> = undir_neighbors[i].keys().copied().collect();
            let k = nbrs.len();
            let clust = if k >= 2 {
                let mut triangles = 0_usize;
                for a_idx in 0..k {
                    for b_idx in (a_idx + 1)..k {
                        if undir_neighbors[nbrs[a_idx]].contains_key(&nbrs[b_idx]) {
                            triangles += 1;
                        }
                    }
                }
                (2.0 * triangles as f64) / ((k * (k - 1)) as f64)
            } else {
                0.0
            };
            if !ablated {
                clustering_sum += clust;
            }

            // Participation coefficient P_i = 1 - sum_m (k_{i,m} / k_i)^2 across networks
            let mut comm_weights: BTreeMap<&str, f64> = BTreeMap::new();
            let mut total_undir_w = 0.0_f64;
            for (&nbr, &w) in &undir_neighbors[i] {
                *comm_weights.entry(self.regions[nbr].network.as_str()).or_insert(0.0) += w;
                total_undir_w += w;
            }
            let participation = if total_undir_w > 0.0 {
                let sq_sum: f64 = comm_weights
                    .values()
                    .map(|&cw| {
                        let frac = cw / total_undir_w;
                        frac * frac
                    })
                    .sum();
                (1.0 - sq_sum).clamp(0.0, 1.0)
            } else {
                0.0
            };

            let s_tot = strength_in[i] + strength_out[i];
            node_metrics.push(NodeTopologyMetrics {
                region_id: self.regions[i].id.clone(),
                degree_total: k,
                strength_in: strength_in[i],
                strength_out: strength_out[i],
                strength_total: s_tot,
                participation_coeff: participation,
                clustering_coeff: clust,
                betweenness_centrality: betweenness[i] / betw_norm,
                communicability_centrality: 0.0,
                mean_conduction_delay_ms: 0.0,
                is_rich_club_hub: !ablated && k >= rc_threshold,
                ablated,
            });
        }

        // Matrix-Exponential Weighted Communicability G = exp(D^{-1/2} W D^{-1/2}) & Conduction Delays
        let comm_mat = self.compute_weighted_communicability_matrix(min_weight);
        let vel_m_s = self.configured_velocity_m_s();
        let mut delay_sum = 0.0_f64;
        let mut delay_cnt = 0_usize;
        let mut node_delay_acc = vec![(0.0_f64, 0_usize); n];
        for edge in &self.edges {
            if !self.is_edge_intact(edge, min_weight) {
                continue;
            }
            if let (Some(&u), Some(&v)) = (idx_of.get(edge.source.as_str()), idx_of.get(edge.target.as_str())) {
                let ca = glam::Vec3::from_array(self.regions[u].coord);
                let cb = glam::Vec3::from_array(self.regions[v].coord);
                let arch = if edge.modality == crate::model::PathwayModality::Commissural { 1.28 } else { 1.14 };
                let len_mm = ((ca.distance(cb) as f64) * arch).max(2.0);
                let tau_ms = len_mm / vel_m_s;
                delay_sum += tau_ms;
                delay_cnt += 1;
                node_delay_acc[u].0 += tau_ms;
                node_delay_acc[u].1 += 1;
                node_delay_acc[v].0 += tau_ms;
                node_delay_acc[v].1 += 1;
            }
        }

        let mut comm_sum = 0.0_f64;
        let mut comm_pairs = 0_usize;
        for i in 0..n {
            if node_metrics[i].ablated {
                continue;
            }
            let mut row_c = 0.0_f64;
            let mut row_n = 0_usize;
            for j in 0..n {
                if i != j && !node_metrics[j].ablated {
                    row_c += comm_mat[i][j];
                    row_n += 1;
                    comm_sum += comm_mat[i][j];
                    comm_pairs += 1;
                }
            }
            node_metrics[i].communicability_centrality = if row_n > 0 { row_c / (row_n as f64) } else { 0.0 };
            node_metrics[i].mean_conduction_delay_ms = if node_delay_acc[i].1 > 0 {
                node_delay_acc[i].0 / (node_delay_acc[i].1 as f64)
            } else {
                0.0
            };
        }

        let mean_clustering = if active_nodes > 0 {
            clustering_sum / (active_nodes as f64)
        } else {
            0.0
        };

        AtlasSummaryMetrics {
            active_nodes,
            total_nodes: n,
            active_edges,
            total_edges: self.edges.len(),
            global_efficiency,
            characteristic_path_length,
            mean_clustering,
            rich_club_coeff_top_quartile,
            mean_communicability: if comm_pairs > 0 { comm_sum / (comm_pairs as f64) } else { 0.0 },
            mean_conduction_delay_ms: if delay_cnt > 0 { delay_sum / (delay_cnt as f64) } else { 0.0 },
            connected_components: components,
            node_metrics,
        }
    }

    fn configured_velocity_m_s(&self) -> f64 {
        if self.conduction_velocity_m_s.is_finite() && self.conduction_velocity_m_s > 0.0 {
            self.conduction_velocity_m_s.max(0.1)
        } else {
            9.6
        }
    }

    pub fn shortest_signaling_path(
        &self,
        source_id: &str,
        target_id: &str,
        min_weight: f64,
    ) -> Option<PathResult> {
        self.shortest_signaling_path_with_velocity(
            source_id,
            target_id,
            min_weight,
            self.configured_velocity_m_s(),
        )
    }

    pub fn shortest_signaling_path_with_velocity(
        &self,
        source_id: &str,
        target_id: &str,
        min_weight: f64,
        conduction_velocity_m_s: f64,
    ) -> Option<PathResult> {
        let vel_m_s = if conduction_velocity_m_s.is_finite() && conduction_velocity_m_s > 0.0 {
            conduction_velocity_m_s.max(0.1)
        } else {
            9.6
        };
        let n = self.regions.len();
        let mut idx_of = HashMap::with_capacity(n);
        for (i, r) in self.regions.iter().enumerate() {
            idx_of.insert(r.id.as_str(), i);
        }
        let (&s, &t) = (idx_of.get(source_id)?, idx_of.get(target_id)?);
        if self.ablated_regions.contains(source_id) || self.ablated_regions.contains(target_id) {
            return None;
        }

        let mut adj: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
        for edge in &self.edges {
            if !self.is_edge_intact(edge, min_weight) || edge.weight <= 0.0 {
                continue;
            }
            if let (Some(&u), Some(&v)) = (
                idx_of.get(edge.source.as_str()),
                idx_of.get(edge.target.as_str()),
            ) {
                adj[u].push((v, edge.weight));
                if !edge.directed {
                    adj[v].push((u, edge.weight));
                }
            }
        }

        let (dist, _, preds, _) = dijkstra_brandes_from(s, n, &adj);
        if !dist[t].is_finite() {
            return None;
        }

        let mut rev_indices = vec![t];
        let mut cur = t;
        let mut bottleneck = f64::INFINITY;
        while cur != s {
            let p = *preds[cur]
                .iter()
                .max_by(|&&a, &&b| {
                    let wa = adj[a]
                        .iter()
                        .filter(|&&(nbr, _)| nbr == cur)
                        .map(|&(_, w)| w)
                        .fold(0.0_f64, f64::max);
                    let wb = adj[b]
                        .iter()
                        .filter(|&&(nbr, _)| nbr == cur)
                        .map(|&(_, w)| w)
                        .fold(0.0_f64, f64::max);
                    wa.total_cmp(&wb).then_with(|| b.cmp(&a))
                })?;
            if let Some(w) = adj[p]
                .iter()
                .filter(|&&(nbr, _)| nbr == cur)
                .map(|&(_, w)| w)
                .reduce(f64::max)
            {
                bottleneck = bottleneck.min(w);
            }
            rev_indices.push(p);
            cur = p;
        }
        rev_indices.reverse();
        let hops: Vec<String> = rev_indices
            .into_iter()
            .map(|i| self.regions[i].id.clone())
            .collect();

        let mut arc_len_mm = 0.0_f64;
        for w_pair in hops.windows(2) {
            if let (Some(&u), Some(&v)) = (idx_of.get(w_pair[0].as_str()), idx_of.get(w_pair[1].as_str())) {
                let ca = glam::Vec3::from_array(self.regions[u].coord);
                let cb = glam::Vec3::from_array(self.regions[v].coord);
                arc_len_mm += ((ca.distance(cb) as f64) * 1.15).max(2.0);
            }
        }
        Some(PathResult {
            source: source_id.to_string(),
            target: target_id.to_string(),
            hops,
            total_distance_cost: dist[t],
            bottleneck_weight: if bottleneck.is_finite() { bottleneck } else { 0.0 },
            arc_length_mm: arc_len_mm,
            conduction_latency_ms: arc_len_mm / vel_m_s,
        })
    }

    /// Computes Crofts & Higham (2009) weighted communicability `G = exp(D^{-1/2} W D^{-1/2})` via 16-term Taylor series.
    pub fn compute_weighted_communicability_matrix(&self, min_weight: f64) -> Vec<Vec<f64>> {
        let n = self.regions.len();
        let mut idx_of = HashMap::with_capacity(n);
        for (i, r) in self.regions.iter().enumerate() {
            idx_of.insert(r.id.as_str(), i);
        }
        let mut sym_w = vec![vec![0.0_f64; n]; n];
        for e in &self.edges {
            if !self.is_edge_intact(e, min_weight) {
                continue;
            }
            if let (Some(&u), Some(&v)) = (idx_of.get(e.source.as_str()), idx_of.get(e.target.as_str())) {
                if u != v {
                    sym_w[u][v] = sym_w[u][v].max(e.weight);
                    if !e.directed {
                        sym_w[v][u] = sym_w[v][u].max(e.weight);
                    } else {
                        sym_w[v][u] = sym_w[v][u].max(e.weight * 0.5);
                    }
                }
            }
        }
        let strengths: Vec<f64> = (0..n).map(|i| sym_w[i].iter().sum()).collect();
        let mut w_tilde = vec![vec![0.0_f64; n]; n];
        for i in 0..n {
            for j in 0..n {
                if sym_w[i][j] > 0.0 && strengths[i] > 0.0 && strengths[j] > 0.0 {
                    w_tilde[i][j] = sym_w[i][j] / (strengths[i] * strengths[j]).sqrt();
                }
            }
        }
        let mut comm = vec![vec![0.0_f64; n]; n];
        let mut term = vec![vec![0.0_f64; n]; n];
        for i in 0..n {
            if !self.ablated_regions.contains(&self.regions[i].id) {
                comm[i][i] = 1.0;
                term[i][i] = 1.0;
            }
        }
        for k in 1..=16 {
            let inv_k = 1.0 / (k as f64);
            let mut next = vec![vec![0.0_f64; n]; n];
            for i in 0..n {
                for m in 0..n {
                    let tim = term[i][m];
                    if tim == 0.0 {
                        continue;
                    }
                    for j in 0..n {
                        next[i][j] += tim * w_tilde[m][j] * inv_k;
                    }
                }
            }
            for i in 0..n {
                for j in 0..n {
                    comm[i][j] += next[i][j];
                }
            }
            term = next;
        }
        comm
    }

    pub fn evaluate_lesion_impact(&self, min_weight: f64) -> LesionDeltaReport {
        let mut intact_clone = self.clone();
        intact_clone.heal_all();
        let intact = intact_clone.compute_summary_metrics(min_weight);
        let current = self.compute_summary_metrics(min_weight);
        let retention = if intact.global_efficiency > 0.0 {
            (current.global_efficiency / intact.global_efficiency) * 100.0
        } else {
            100.0
        };
        LesionDeltaReport {
            intact_efficiency: intact.global_efficiency,
            lesioned_efficiency: current.global_efficiency,
            efficiency_retention_pct: retention,
            intact_components: intact.connected_components,
            lesioned_components: current.connected_components,
        }
    }

    /// Computes Newman weighted modularity `Q` over intact regions partitioned by `network`.
    pub fn compute_modularity_q(&self, min_weight: f64) -> (f64, usize) {
        let n = self.regions.len();
        let mut idx_of = HashMap::with_capacity(n);
        let mut active_communities = std::collections::BTreeSet::new();
        for (i, r) in self.regions.iter().enumerate() {
            idx_of.insert(r.id.as_str(), i);
            if !self.ablated_regions.contains(&r.id) {
                active_communities.insert(r.network.as_str());
            }
        }
        let mut sym_w = vec![vec![0.0_f64; n]; n];
        for e in &self.edges {
            if !self.is_edge_intact(e, min_weight) || e.weight <= 0.0 {
                continue;
            }
            if let (Some(&u), Some(&v)) = (
                idx_of.get(e.source.as_str()),
                idx_of.get(e.target.as_str()),
            ) {
                if u != v {
                    sym_w[u][v] = sym_w[u][v].max(e.weight);
                    sym_w[v][u] = sym_w[v][u].max(e.weight);
                }
            }
        }
        let strengths: Vec<f64> = (0..n).map(|i| sym_w[i].iter().sum()).collect();
        let two_m: f64 = strengths.iter().sum();
        if two_m <= 1e-12 {
            return (0.0, active_communities.len());
        }
        let mut q_acc = 0.0_f64;
        for i in 0..n {
            if self.ablated_regions.contains(&self.regions[i].id) {
                continue;
            }
            for j in 0..n {
                if self.ablated_regions.contains(&self.regions[j].id) {
                    continue;
                }
                if self.regions[i].network == self.regions[j].network {
                    q_acc += sym_w[i][j] - (strengths[i] * strengths[j]) / two_m;
                }
            }
        }
        ((q_acc / two_m).clamp(-0.5, 1.0), active_communities.len())
    }

    /// Computes a single-connectome comparative graph-topology digest entry.
    pub fn compute_topology_digest_entry(&self, min_weight: f64, seed: u64) -> TopologyDigestEntry {
        let summary = self.compute_summary_metrics(min_weight);
        let sys = self.compute_systems_neuro_report(min_weight, seed);
        let (modularity_q, community_count) = self.compute_modularity_q(min_weight);
        TopologyDigestEntry {
            preset_id: self.id.clone(),
            organism: self.organism.clone(),
            active_nodes: summary.active_nodes,
            active_edges: summary.active_edges,
            connected_components: summary.connected_components,
            global_efficiency: summary.global_efficiency,
            mean_clustering_coeff: summary.mean_clustering,
            characteristic_path_length: summary.characteristic_path_length,
            small_world_sigma: sys.null_benchmark.small_world_sigma,
            rich_club_coeff: summary.rich_club_coeff_top_quartile,
            rich_club_normalized: sys.null_benchmark.rich_club_normalized,
            modularity_q,
            community_count,
        }
    }

    /// Simulates progressive node removal under Targeted Hub (Strength/Degree, Betweenness,
    /// Rich-Club) vs. Random Failure attacks, returning global efficiency retention curves,
    /// largest connected component (LCC) fractions, `R_auc`, and `50%` collapse thresholds.
    pub fn compute_attack_robustness(
        &self,
        min_weight: f64,
        steps: usize,
        random_trials: usize,
        seed: u64,
    ) -> AttackRobustnessReport {
        let n = self.regions.len();
        let summary = self.compute_summary_metrics(min_weight);
        let mut idx_of = HashMap::with_capacity(n);
        let mut active_indices = Vec::new();
        for (i, r) in self.regions.iter().enumerate() {
            idx_of.insert(r.id.as_str(), i);
            if !self.ablated_regions.contains(&r.id) {
                active_indices.push(i);
            }
        }
        let n_act = active_indices.len();
        let mut dir_adj: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
        let mut undir_adj: Vec<Vec<usize>> = vec![Vec::new(); n];
        for e in &self.edges {
            if !self.is_edge_intact(e, min_weight) {
                continue;
            }
            if let (Some(&u), Some(&v)) = (
                idx_of.get(e.source.as_str()),
                idx_of.get(e.target.as_str()),
            ) {
                if u != v {
                    let w = e.weight.max(1e-6);
                    dir_adj[u].push((v, w));
                    if !e.directed {
                        dir_adj[v].push((u, w));
                    }
                    if !undir_adj[u].contains(&v) {
                        undir_adj[u].push(v);
                    }
                    if !undir_adj[v].contains(&u) {
                        undir_adj[v].push(u);
                    }
                }
            }
        }

        let eval_masked = |alive: &[bool]| -> (f64, usize, usize) {
            let mut alive_nodes = Vec::new();
            for &i in &active_indices {
                if alive[i] {
                    alive_nodes.push(i);
                }
            }
            let m = alive_nodes.len();
            if m <= 1 {
                return (0.0, m, m);
            }
            // Global efficiency on active subgraph
            let mut inv_sum = 0.0_f64;
            let mut dist = vec![f64::INFINITY; n];
            let mut settled = vec![false; n];
            let mut heap = BinaryHeap::new();
            for &src in &alive_nodes {
                dist.fill(f64::INFINITY);
                settled.fill(false);
                heap.clear();
                dist[src] = 0.0;
                heap.push(State { cost: 0.0, node: src });
                while let Some(State { cost, node }) = heap.pop() {
                    if settled[node] || cost > dist[node] + 1e-12 {
                        continue;
                    }
                    settled[node] = true;
                    for &(nxt, w) in &dir_adj[node] {
                        if !alive[nxt] {
                            continue;
                        }
                        let nc = cost + 1.0 / w;
                        if nc + 1e-12 < dist[nxt] {
                            dist[nxt] = nc;
                            heap.push(State { cost: nc, node: nxt });
                        }
                    }
                }
                for &dst in &alive_nodes {
                    if dst != src && dist[dst].is_finite() && dist[dst] > 1e-12 {
                        inv_sum += 1.0 / dist[dst];
                    }
                }
            }
            let eff = inv_sum / ((m * (m - 1)) as f64);

            // Undirected connected components and LCC size
            let mut seen = vec![false; n];
            let mut comps = 0usize;
            let mut max_comp = 0usize;
            let mut queue = std::collections::VecDeque::new();
            for &root in &alive_nodes {
                if seen[root] {
                    continue;
                }
                comps += 1;
                seen[root] = true;
                queue.clear();
                queue.push_back(root);
                let mut sz = 0usize;
                while let Some(cur) = queue.pop_front() {
                    sz += 1;
                    for &nbr in &undir_adj[cur] {
                        if alive[nbr] && !seen[nbr] {
                            seen[nbr] = true;
                            queue.push_back(nbr);
                        }
                    }
                }
                if sz > max_comp {
                    max_comp = sz;
                }
            }
            (eff, max_comp, comps)
        };

        let intact_eff = summary.global_efficiency.max(1e-9);
        let step_count = steps.clamp(4, 24);
        let trials = random_trials.clamp(1, 32);

        let build_order = |strategy: AttackStrategy, trial_seed: u64| -> Vec<usize> {
            let mut ranked: Vec<(f64, usize)> = active_indices
                .iter()
                .map(|&idx| {
                    let nm = &summary.node_metrics[idx];
                    let score = match strategy {
                        AttackStrategy::TargetedDegree => {
                            nm.strength_total + 1e-3 * (nm.degree_total as f64)
                        }
                        AttackStrategy::TargetedBetweenness => {
                            nm.betweenness_centrality + 1e-4 * nm.strength_total
                        }
                        AttackStrategy::TargetedRichClub => {
                            let rc = if nm.is_rich_club_hub { 1000.0 } else { 0.0 };
                            rc + nm.strength_total + 0.1 * (nm.degree_total as f64)
                        }
                        AttackStrategy::RandomFailure => {
                            // SplitMix64 deterministic key per node
                            let mut z = trial_seed
                                ^ ((idx as u64).wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                            z ^= z >> 31;
                            (z as f64) / (u64::MAX as f64)
                        }
                    };
                    (score, idx)
                })
                .collect();
            ranked.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            ranked.into_iter().map(|(_, idx)| idx).collect()
        };

        let mut curves = Vec::with_capacity(AttackStrategy::ALL.len());
        let mut auc_targeted_min = 1.0_f64;
        let mut auc_random = 0.0_f64;

        for strategy in AttackStrategy::ALL {
            let mut pts = Vec::with_capacity(step_count + 1);
            let trial_runs = if strategy == AttackStrategy::RandomFailure {
                trials
            } else {
                1
            };
            let orders: Vec<Vec<usize>> = (0..trial_runs)
                .map(|t| build_order(strategy, seed.wrapping_add((t as u64).wrapping_mul(0x517cc1b7))))
                .collect();

            for s in 0..=step_count {
                let frac = (0.90 * (s as f64)) / (step_count as f64);
                let rem_cnt = ((frac * (n_act as f64)).round() as usize).min(n_act);
                let mut ret_sum = 0.0_f64;
                let mut lcc_sum = 0.0_f64;
                let mut comp_sum = 0.0_f64;
                for ord in &orders {
                    let mut alive = vec![false; n];
                    for &i in &active_indices {
                        alive[i] = true;
                    }
                    for &drop_idx in ord.iter().take(rem_cnt) {
                        alive[drop_idx] = false;
                    }
                    let (eff, max_comp, comps) = eval_masked(&alive);
                    let ret = ((eff / intact_eff) * 100.0).clamp(0.0, 100.0);
                    let lcc = if n_act > 0 {
                        (max_comp as f64) / (n_act as f64)
                    } else {
                        0.0
                    };
                    ret_sum += ret;
                    lcc_sum += lcc;
                    comp_sum += comps as f64;
                }
                let tr = trial_runs as f64;
                pts.push(AttackCurvePoint {
                    removed_fraction: (frac * 10000.0).round() / 10000.0,
                    removed_count: rem_cnt,
                    efficiency_retention_pct: ((ret_sum / tr) * 100.0).round() / 100.0,
                    lcc_fraction: ((lcc_sum / tr) * 10000.0).round() / 10000.0,
                    connected_components: (comp_sum / tr).round() as usize,
                });
            }

            // Trapezoidal normalized AUC over [0, 0.90]
            let mut trap = 0.0_f64;
            for w in pts.windows(2) {
                let df = w[1].removed_fraction - w[0].removed_fraction;
                let avg_r = 0.5 * (w[0].efficiency_retention_pct + w[1].efficiency_retention_pct) / 100.0;
                trap += df * avg_r;
            }
            let auc = (trap / 0.90).clamp(0.0, 1.0);
            let collapse_50 = pts
                .iter()
                .find(|p| p.efficiency_retention_pct <= 50.0)
                .map(|p| p.removed_fraction);

            if strategy == AttackStrategy::RandomFailure {
                auc_random = auc;
            } else if auc < auc_targeted_min {
                auc_targeted_min = auc;
            }

            curves.push(AttackStrategyCurve {
                strategy_code: strategy.code().to_string(),
                strategy_label: strategy.label().to_string(),
                robustness_auc: (auc * 10000.0).round() / 10000.0,
                collapse_50_pct_fraction: collapse_50,
                points: pts,
            });
        }

        AttackRobustnessReport {
            preset_id: self.id.clone(),
            organism: self.organism.clone(),
            intact_efficiency: summary.global_efficiency,
            intact_nodes: n_act,
            steps: step_count,
            random_trials: trials,
            seed,
            hub_vulnerability_index: ((auc_random - auc_targeted_min) * 10000.0).round() / 10000.0,
            curves,
        }
    }
}

/// Weighted Dijkstra + Brandes shortest-path DAG (`dist`, path counts `sigma`,
/// tied predecessors `preds`, and non-decreasing distance settle `order`).
pub(crate) fn dijkstra_brandes_from(
    start: usize,
    n: usize,
    adj: &[Vec<(usize, f64)>],
) -> (Vec<f64>, Vec<f64>, Vec<Vec<usize>>, Vec<usize>) {
    let mut dist = vec![f64::INFINITY; n];
    let mut sigma = vec![0.0_f64; n];
    let mut preds = vec![Vec::new(); n];
    let mut order = Vec::with_capacity(n);
    let mut settled = vec![false; n];
    let mut heap = BinaryHeap::new();

    dist[start] = 0.0;
    sigma[start] = 1.0;
    heap.push(State {
        cost: 0.0,
        node: start,
    });

    while let Some(State { cost, node }) = heap.pop() {
        if settled[node] || cost > dist[node] + 1e-12 {
            continue;
        }
        settled[node] = true;
        order.push(node);

        for &(next, weight) in &adj[node] {
            let step_cost = 1.0 / weight.max(1e-6);
            let next_cost = cost + step_cost;
            if next_cost + 1e-12 < dist[next] {
                dist[next] = next_cost;
                sigma[next] = sigma[node];
                preds[next].clear();
                preds[next].push(node);
                heap.push(State {
                    cost: next_cost,
                    node: next,
                });
            } else if (next_cost - dist[next]).abs() <= 1e-12 {
                sigma[next] += sigma[node];
                if !preds[next].contains(&node) {
                    preds[next].push(node);
                }
            }
        }
    }

    (dist, sigma, preds, order)
}

#[cfg(test)]
mod tests {
    use crate::model::{
        AtlasScale, BrainRegion, ConnectomeAtlas, Hemisphere, PathwayEdge, PathwayModality,
        ReceptorProfile,
    };
    use crate::presets::human_mni152_atlas;
    use std::collections::BTreeSet;

    #[test]
    fn brandes_tracks_tied_shortest_paths_symmetrically() {
        let mk_reg = |id: &str, coord: [f32; 3]| BrainRegion {
            id: id.to_string(),
            name: id.to_string(),
            network: "Net".to_string(),
            hemisphere: Hemisphere::Midline,
            coord,
            radius_mm: 4.0,
            color_hex: "#38bdf8".to_string(),
            citation_url: String::new(),
            notes: String::new(),
            what_it_does: String::new(),
            inputs_prose: String::new(),
            outputs_prose: String::new(),
            receptors: ReceptorProfile::default(),
        };
        let mk_edge = |s: &str, t: &str| PathwayEdge {
            source: s.to_string(),
            target: t.to_string(),
            weight: 1.0,
            tract_name: "T".to_string(),
            modality: PathwayModality::Association,
            directed: false,
            synapse_count_est: None,
        };
        let diamond = ConnectomeAtlas {
            id: "diamond".to_string(),
            title: "Diamond".to_string(),
            organism: "Test".to_string(),
            coordinate_space: "Test".to_string(),
            scale: AtlasScale::MacroParcellation,
            reference_summary: String::new(),
            primary_citation_url: String::new(),
            benchmark_neurons_or_parcels: String::new(),
            benchmark_synapses_or_tracts: String::new(),
            conduction_velocity_m_s: 9.6,
            regions: vec![
                mk_reg("N0", [0.0, 0.0, 0.0]),
                mk_reg("N1", [-10.0, 10.0, 0.0]),
                mk_reg("N2", [10.0, 10.0, 0.0]),
                mk_reg("N3", [0.0, 20.0, 0.0]),
            ],
            edges: vec![
                mk_edge("N0", "N1"),
                mk_edge("N0", "N2"),
                mk_edge("N1", "N3"),
                mk_edge("N2", "N3"),
            ],
            ablated_regions: BTreeSet::new(),
            severed_tracts: BTreeSet::new(),
        };
        let summary = diamond.compute_summary_metrics(0.0);
        let b0 = summary.node_metrics[0].betweenness_centrality;
        let b1 = summary.node_metrics[1].betweenness_centrality;
        let b2 = summary.node_metrics[2].betweenness_centrality;
        let b3 = summary.node_metrics[3].betweenness_centrality;
        // On a symmetric 4-cycle N0-N1-N3-N2, every vertex splits 2 tied paths (1.0 / 6.0)
        assert!((b1 - b2).abs() < 1e-9, "Tied shortest paths must yield equal betweenness: {b1} vs {b2}");
        assert!((b1 - (1.0 / 6.0)).abs() < 1e-9, "Expected 1/6, got {b1}");
        assert!((b0 - b3).abs() < 1e-9 && (b0 - b1).abs() < 1e-9);
    }

    #[test]
    fn shortest_signaling_path_scales_latency_by_configured_velocity() {
        let mut atlas = human_mni152_atlas();
        let p_base = atlas
            .shortest_signaling_path("LANG.Wernicke_L", "LANG.Broca_L", 0.0)
            .expect("path exists");
        atlas.conduction_velocity_m_s = 19.2;
        let p_fast = atlas
            .shortest_signaling_path("LANG.Wernicke_L", "LANG.Broca_L", 0.0)
            .expect("path exists");
        assert!(
            (p_fast.conduction_latency_ms * 2.0 - p_base.conduction_latency_ms).abs() < 1e-9,
            "Doubling velocity should halve latency: base={} fast={}",
            p_base.conduction_latency_ms,
            p_fast.conduction_latency_ms
        );
        let m_base = human_mni152_atlas().compute_summary_metrics(0.0);
        let m_fast = atlas.compute_summary_metrics(0.0);
        assert!((m_fast.mean_conduction_delay_ms * 2.0 - m_base.mean_conduction_delay_ms).abs() < 1e-9);
    }

    #[test]
    fn modularity_q_is_positive_for_clustered_two_community_graph() {
        let mk_reg = |id: &str, net: &str, coord: [f32; 3]| BrainRegion {
            id: id.to_string(),
            name: id.to_string(),
            network: net.to_string(),
            hemisphere: Hemisphere::Midline,
            coord,
            radius_mm: 4.0,
            color_hex: "#38bdf8".to_string(),
            citation_url: String::new(),
            notes: String::new(),
            what_it_does: String::new(),
            inputs_prose: String::new(),
            outputs_prose: String::new(),
            receptors: ReceptorProfile::default(),
        };
        let mk_edge = |s: &str, t: &str, w: f64| PathwayEdge {
            source: s.to_string(),
            target: t.to_string(),
            weight: w,
            tract_name: "T".to_string(),
            modality: PathwayModality::Association,
            directed: false,
            synapse_count_est: None,
        };
        let atlas = ConnectomeAtlas {
            id: "two_comm".to_string(),
            title: "TwoComm".to_string(),
            organism: "Test".to_string(),
            coordinate_space: "Test".to_string(),
            scale: AtlasScale::MacroParcellation,
            reference_summary: String::new(),
            primary_citation_url: String::new(),
            benchmark_neurons_or_parcels: String::new(),
            benchmark_synapses_or_tracts: String::new(),
            conduction_velocity_m_s: 9.6,
            regions: vec![
                mk_reg("A1", "Alpha", [0.0, 0.0, 0.0]),
                mk_reg("A2", "Alpha", [5.0, 0.0, 0.0]),
                mk_reg("A3", "Alpha", [0.0, 5.0, 0.0]),
                mk_reg("B1", "Beta", [30.0, 0.0, 0.0]),
                mk_reg("B2", "Beta", [35.0, 0.0, 0.0]),
                mk_reg("B3", "Beta", [30.0, 5.0, 0.0]),
            ],
            edges: vec![
                mk_edge("A1", "A2", 1.0),
                mk_edge("A2", "A3", 1.0),
                mk_edge("A1", "A3", 1.0),
                mk_edge("B1", "B2", 1.0),
                mk_edge("B2", "B3", 1.0),
                mk_edge("B1", "B3", 1.0),
                mk_edge("A1", "B1", 0.2),
            ],
            ablated_regions: BTreeSet::new(),
            severed_tracts: BTreeSet::new(),
        };
        let (q, comms) = atlas.compute_modularity_q(0.0);
        assert_eq!(comms, 2);
        assert!(q > 0.35 && q <= 1.0, "Expected strongly positive modularity Q, got {q}");
    }

    #[test]
    fn comparative_topology_digest_covers_all_four_presets_and_exports_json_csv() {
        let digest = crate::compute_all_presets_topology_digest(0.0, 1337);
        assert_eq!(digest.entries.len(), 4);
        for e in &digest.entries {
            assert!(e.active_nodes >= 20);
            assert!(e.active_edges >= 30);
            assert!(e.small_world_sigma.is_finite() && e.small_world_sigma > 0.0);
            assert!(e.mean_clustering_coeff.is_finite() && e.mean_clustering_coeff >= 0.0);
            assert!(e.characteristic_path_length.is_finite() && e.characteristic_path_length > 0.0);
            assert!(e.rich_club_coeff.is_finite() && e.rich_club_coeff >= 0.0);
            assert!(e.modularity_q.is_finite() && e.modularity_q >= -0.5 && e.modularity_q <= 1.0);
            assert!(e.community_count >= 4);
        }

        let json = digest.to_json_pretty().expect("serialize digest json");
        let parsed: crate::ComparativeTopologyDigest =
            serde_json::from_str(&json).expect("roundtrip digest json");
        assert_eq!(parsed.entries.len(), 4);

        let csv = digest.to_csv();
        let lines: Vec<&str> = csv.lines().collect();
        assert_eq!(lines.len(), 5);
        assert!(lines[0].contains("small_world_sigma"));
        assert!(lines[0].contains("modularity_q"));
        assert!(lines[0].contains("rich_club_coeff"));
    }

    #[test]
    fn lesion_alters_topology_digest_entry_and_csv_escapes_commas() {
        let mut human = human_mni152_atlas();
        let intact = human.compute_topology_digest_entry(0.0, 1337);
        human.toggle_region_ablation("LANG.Broca_L");
        let lesioned = human.compute_topology_digest_entry(0.0, 1337);
        assert_eq!(lesioned.active_nodes + 1, intact.active_nodes);
        assert!(lesioned.global_efficiency < intact.global_efficiency);

        let mut custom = intact.clone();
        custom.organism = "Homo sapiens, MNI152".to_string();
        let digest = crate::ComparativeTopologyDigest {
            min_weight: 0.0,
            seed: 1337,
            entries: vec![custom],
        };
        let csv = digest.to_csv();
        assert!(csv.contains("\"Homo sapiens, MNI152\""));
    }

    #[test]
    fn targeted_hub_attack_degrades_efficiency_faster_than_random_failure() {
        let human = human_mni152_atlas();
        let rep = human.compute_attack_robustness(0.0, 9, 6, 1337);
        assert_eq!(rep.curves.len(), 4);
        assert_eq!(rep.intact_nodes, human.regions.len());

        let targeted_deg = rep
            .curves
            .iter()
            .find(|c| c.strategy_code == "targeted_degree")
            .expect("targeted_degree curve");
        let random_fail = rep
            .curves
            .iter()
            .find(|c| c.strategy_code == "random_failure")
            .expect("random_failure curve");

        assert!(
            targeted_deg.robustness_auc < random_fail.robustness_auc,
            "Targeted hub removal AUC ({}) should be lower than random failure ({})",
            targeted_deg.robustness_auc,
            random_fail.robustness_auc
        );
        assert!(rep.hub_vulnerability_index > 0.0);

        let csv = rep.to_csv();
        assert!(csv.starts_with("preset_id,organism,strategy_code,"));
        assert_eq!(csv.lines().count(), 4 * 10 + 1);

        let json = rep.to_json_pretty().expect("serialize attack robustness");
        let parsed: crate::AttackRobustnessReport =
            serde_json::from_str(&json).expect("deserialize attack robustness");
        assert_eq!(parsed.curves.len(), 4);
    }
}
