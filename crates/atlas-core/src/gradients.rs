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

//! Diffusion Map Structural Gradients (`G1`–`G3`, Coifman & Lafon 2006; Margulies et al. 2016)
//! and Guimerà–Amaral (2005) Modular Cartographic Role Decomposition (`z`, `P`, `R1`–`R7`)
//! in 100% safe Rust.

use crate::control_harmonics::jacobi_eigen_symmetric;
use crate::model::ConnectomeAtlas;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};

/// Mesoscale module-hub z-score threshold (adapted for 4–8 ROI functional modules where
/// exact sample z-scores are mathematically bounded by `sqrt(n_m - 1)`).
pub const MESOSCALE_HUB_Z_THRESHOLD: f64 = 1.25;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CartographicRole {
    R1UltraPeripheral,
    R2Peripheral,
    R3SatelliteConnector,
    R4KinlessNonHub,
    R5ProvincialHub,
    R6ConnectorHub,
    R7KinlessHub,
}

impl CartographicRole {
    pub fn code(self) -> &'static str {
        match self {
            Self::R1UltraPeripheral => "R1",
            Self::R2Peripheral => "R2",
            Self::R3SatelliteConnector => "R3",
            Self::R4KinlessNonHub => "R4",
            Self::R5ProvincialHub => "R5",
            Self::R6ConnectorHub => "R6",
            Self::R7KinlessHub => "R7",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::R1UltraPeripheral => "R1 Ultra-Peripheral",
            Self::R2Peripheral => "R2 Peripheral",
            Self::R3SatelliteConnector => "R3 Satellite Connector",
            Self::R4KinlessNonHub => "R4 Kinless Non-Hub",
            Self::R5ProvincialHub => "R5 Provincial Hub",
            Self::R6ConnectorHub => "R6 Connector Hub",
            Self::R7KinlessHub => "R7 Kinless Hub",
        }
    }

    pub fn classify(within_module_z: f64, participation_coeff: f64) -> Self {
        if within_module_z < MESOSCALE_HUB_Z_THRESHOLD {
            if participation_coeff <= 0.05 {
                Self::R1UltraPeripheral
            } else if participation_coeff <= 0.62 {
                Self::R2Peripheral
            } else if participation_coeff <= 0.80 {
                Self::R3SatelliteConnector
            } else {
                Self::R4KinlessNonHub
            }
        } else if participation_coeff <= 0.30 {
            Self::R5ProvincialHub
        } else if participation_coeff <= 0.75 {
            Self::R6ConnectorHub
        } else {
            Self::R7KinlessHub
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NodeGradientCartography {
    pub region_id: String,
    pub network: String,
    pub g1: f64,
    pub g2: f64,
    pub g3: f64,
    pub gradient_eccentricity: f64,
    pub within_module_z: f64,
    pub participation_coeff: f64,
    pub role: CartographicRole,
    pub role_code: String,
    pub role_label: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GradientsCartographyReport {
    pub preset_id: String,
    pub active_nodes: usize,
    pub active_edges: usize,
    pub diffusion_alpha: f64,
    pub eigenvalues_top3: [f64; 3],
    pub variance_explained_pct: [f64; 3],
    pub g1_span: f64,
    pub mean_eccentricity: f64,
    pub mean_participation_coeff: f64,
    pub connector_hub_count: usize,
    pub provincial_hub_count: usize,
    pub satellite_connector_count: usize,
    pub node_profiles: Vec<NodeGradientCartography>,
}

impl ConnectomeAtlas {
    /// Computes Coifman–Lafon / Margulies diffusion map structural gradients (`G1`–`G3`)
    /// via cosine affinity + anisotropic density normalization (`alpha`, default `0.5`)
    /// alongside Guimerà–Amaral modular cartographic roles (`z`, `P`, `R1`–`R7`).
    pub fn compute_gradients_and_cartography(
        &self,
        min_weight: f64,
        alpha: f64,
    ) -> GradientsCartographyReport {
        let alpha = alpha.clamp(0.0, 1.0);
        let active_regions: Vec<_> = self
            .regions
            .iter()
            .filter(|r| !self.ablated_regions.contains(&r.id))
            .collect();
        let n = active_regions.len();

        let mut id_to_idx: HashMap<&str, usize> = HashMap::with_capacity(n);
        for (i, r) in active_regions.iter().enumerate() {
            id_to_idx.insert(r.id.as_str(), i);
        }

        let mut w = vec![vec![0.0_f64; n]; n];
        let mut active_edges = 0_usize;
        for e in &self.edges {
            if self.severed_tracts.contains(&e.tract_name) || e.weight < min_weight {
                continue;
            }
            if let (Some(&u), Some(&v)) = (
                id_to_idx.get(e.source.as_str()),
                id_to_idx.get(e.target.as_str()),
            ) {
                if u != v {
                    let wt = e.weight.max(0.0);
                    w[u][v] += wt;
                    w[v][u] += wt;
                    active_edges += 1;
                }
            }
        }

        if n == 0 {
            return GradientsCartographyReport {
                preset_id: self.id.clone(),
                active_nodes: 0,
                active_edges: 0,
                diffusion_alpha: alpha,
                eigenvalues_top3: [0.0; 3],
                variance_explained_pct: [0.0; 3],
                g1_span: 0.0,
                mean_eccentricity: 0.0,
                mean_participation_coeff: 0.0,
                connector_hub_count: 0,
                provincial_hub_count: 0,
                satellite_connector_count: 0,
                node_profiles: Vec::new(),
            };
        }

        // 1. Cosine affinity matrix A_ij over structural connectivity profiles (Margulies et al. 2016)
        let row_norms: Vec<f64> = w
            .iter()
            .map(|row| row.iter().map(|v| v * v).sum::<f64>().sqrt())
            .collect();
        let mut aff = vec![vec![0.0_f64; n]; n];
        for i in 0..n {
            aff[i][i] = 1.0;
            for j in (i + 1)..n {
                let denom = row_norms[i] * row_norms[j];
                let cos_sim = if denom > 1e-12 {
                    let dot: f64 = w[i].iter().zip(w[j].iter()).map(|(a, b)| a * b).sum();
                    (dot / denom).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                // Blend slight direct structural affinity so sparse isolated pairs stay connected
                let val = (0.85 * cos_sim + 0.15 * (w[i][j] / (row_norms[i].max(row_norms[j]).max(1e-9))).clamp(0.0, 1.0))
                    .clamp(0.0, 1.0);
                aff[i][j] = val;
                aff[j][i] = val;
            }
        }

        // 2. Anisotropic Fokker-Planck density normalization: K_ij = A_ij / (q_i^alpha * q_j^alpha)
        let q: Vec<f64> = aff
            .iter()
            .map(|row| row.iter().sum::<f64>().max(1e-12))
            .collect();
        let mut k_mat = vec![vec![0.0_f64; n]; n];
        for i in 0..n {
            for j in 0..n {
                let scale = q[i].powf(alpha) * q[j].powf(alpha);
                k_mat[i][j] = aff[i][j] / scale.max(1e-12);
            }
        }

        // 3. Symmetric normalized Markov operator S = D^-1/2 K D^-1/2
        let d: Vec<f64> = k_mat
            .iter()
            .map(|row| row.iter().sum::<f64>().max(1e-12))
            .collect();
        let mut s_mat = vec![vec![0.0_f64; n]; n];
        for i in 0..n {
            for j in 0..n {
                s_mat[i][j] = k_mat[i][j] / (d[i] * d[j]).sqrt().max(1e-12);
            }
        }

        // 4. Eigendecomposition (ascending eigenvalues; index n-1 is trivial lambda_0 ~ 1.0)
        let (evals, evecs) = jacobi_eigen_symmetric(&s_mat, 80);
        let non_trivial_count = n.saturating_sub(1);
        let total_non_trivial_sq: f64 = evals
            .iter()
            .take(non_trivial_count)
            .map(|lam| lam * lam)
            .sum::<f64>()
            .max(1e-12);

        let mut eigenvalues_top3 = [0.0_f64; 3];
        let mut variance_explained_pct = [0.0_f64; 3];
        let mut grads = vec![[0.0_f64; 3]; n];

        for g_idx in 0..3 {
            if n > g_idx + 1 {
                let col = n - 2 - g_idx;
                let lam = evals[col];
                eigenvalues_top3[g_idx] = lam;
                variance_explained_pct[g_idx] = (lam * lam / total_non_trivial_sq) * 100.0;

                let mut vec_g = vec![0.0_f64; n];
                for i in 0..n {
                    vec_g[i] = lam * (evecs[i][col] / d[i].sqrt().max(1e-12));
                }
                let mean = vec_g.iter().sum::<f64>() / n as f64;
                for v in &mut vec_g {
                    *v -= mean;
                }
                // Deterministic sign orientation: first node with |v| > 1e-6 is positive
                if let Some(&first_sig) = vec_g.iter().find(|v| v.abs() > 1e-6) {
                    if first_sig < 0.0 {
                        for v in &mut vec_g {
                            *v = -*v;
                        }
                    }
                }
                for i in 0..n {
                    grads[i][g_idx] = vec_g[i];
                }
            }
        }

        // 5. Guimerà-Amaral (2005) modular cartography (within-module z and participation coeff P)
        let mut module_members: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
        for (i, r) in active_regions.iter().enumerate() {
            module_members
                .entry(r.network.as_str())
                .or_default()
                .push(i);
        }

        let mut within_strength = vec![0.0_f64; n];
        let mut participation = vec![0.0_f64; n];
        for i in 0..n {
            let total_s: f64 = w[i].iter().sum();
            let my_net = active_regions[i].network.as_str();
            let mut per_mod: HashMap<&str, f64> = HashMap::new();
            for (j, &wt) in w[i].iter().enumerate() {
                if wt > 0.0 {
                    *per_mod.entry(active_regions[j].network.as_str()).or_insert(0.0) += wt;
                }
            }
            within_strength[i] = per_mod.get(my_net).copied().unwrap_or(0.0);
            if total_s > 1e-12 {
                let sum_sq: f64 = per_mod
                    .values()
                    .map(|&ks| {
                        let frac = ks / total_s;
                        frac * frac
                    })
                    .sum();
                participation[i] = (1.0 - sum_sq).clamp(0.0, 1.0);
            } else {
                participation[i] = 0.0;
            }
        }

        let mut within_z = vec![0.0_f64; n];
        for members in module_members.values() {
            if members.len() <= 1 {
                continue;
            }
            let mean = members.iter().map(|&idx| within_strength[idx]).sum::<f64>()
                / members.len() as f64;
            let var = members
                .iter()
                .map(|&idx| {
                    let diff = within_strength[idx] - mean;
                    diff * diff
                })
                .sum::<f64>()
                / members.len() as f64;
            let sd = var.sqrt();
            if sd > 1e-9 {
                for &idx in members {
                    within_z[idx] = (within_strength[idx] - mean) / sd;
                }
            }
        }

        let mut node_profiles = Vec::with_capacity(n);
        let mut g1_min = f64::INFINITY;
        let mut g1_max = f64::NEG_INFINITY;
        let mut ecc_sum = 0.0_f64;
        let mut p_sum = 0.0_f64;
        let mut connector_hub_count = 0_usize;
        let mut provincial_hub_count = 0_usize;
        let mut satellite_connector_count = 0_usize;

        for (i, r) in active_regions.iter().enumerate() {
            let [g1, g2, g3] = grads[i];
            let ecc = (g1 * g1 + g2 * g2 + g3 * g3).sqrt();
            if g1 < g1_min {
                g1_min = g1;
            }
            if g1 > g1_max {
                g1_max = g1;
            }
            ecc_sum += ecc;
            p_sum += participation[i];
            let role = CartographicRole::classify(within_z[i], participation[i]);
            match role {
                CartographicRole::R6ConnectorHub => connector_hub_count += 1,
                CartographicRole::R5ProvincialHub => provincial_hub_count += 1,
                CartographicRole::R3SatelliteConnector => satellite_connector_count += 1,
                _ => {}
            }
            node_profiles.push(NodeGradientCartography {
                region_id: r.id.clone(),
                network: r.network.clone(),
                g1,
                g2,
                g3,
                gradient_eccentricity: ecc,
                within_module_z: within_z[i],
                participation_coeff: participation[i],
                role,
                role_code: role.code().to_string(),
                role_label: role.label().to_string(),
            });
        }

        let g1_span = if g1_max.is_finite() && g1_min.is_finite() {
            (g1_max - g1_min).max(0.0)
        } else {
            0.0
        };

        GradientsCartographyReport {
            preset_id: self.id.clone(),
            active_nodes: n,
            active_edges,
            diffusion_alpha: alpha,
            eigenvalues_top3,
            variance_explained_pct,
            g1_span,
            mean_eccentricity: ecc_sum / n as f64,
            mean_participation_coeff: p_sum / n as f64,
            connector_hub_count,
            provincial_hub_count,
            satellite_connector_count,
            node_profiles,
        }
    }
}

impl GradientsCartographyReport {
    pub fn to_csv(&self) -> String {
        let mut out = String::from(
            "preset_id,region_id,network,g1,g2,g3,gradient_eccentricity,within_module_z,participation_coeff,role_code,role_label\n",
        );
        for n in &self.node_profiles {
            out.push_str(&format!(
                "{},{},\"{}\",{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{},\"{}\"\n",
                self.preset_id,
                n.region_id,
                n.network.replace('"', "\"\""),
                n.g1,
                n.g2,
                n.g3,
                n.gradient_eccentricity,
                n.within_module_z,
                n.participation_coeff,
                n.role_code,
                n.role_label
            ));
        }
        out
    }

    pub fn format_table(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!(
            "Diffusion Map Gradients (G1-G3) & Guimera-Amaral Cartography [{}]\n",
            self.preset_id
        ));
        out.push_str(&format!(
            "Nodes: {} | Edges: {} | alpha={:.2} | VarExpl: G1 {:.1}%, G2 {:.1}%, G3 {:.1}% | G1 Span: {:.4}\n",
            self.active_nodes,
            self.active_edges,
            self.diffusion_alpha,
            self.variance_explained_pct[0],
            self.variance_explained_pct[1],
            self.variance_explained_pct[2],
            self.g1_span
        ));
        out.push_str(&format!(
            "Mean <P>: {:.3} | Mean Ecc: {:.4} | Connector Hubs (R6): {} | Provincial Hubs (R5): {} | Satellite Connectors (R3): {}\n",
            self.mean_participation_coeff,
            self.mean_eccentricity,
            self.connector_hub_count,
            self.provincial_hub_count,
            self.satellite_connector_count
        ));
        out.push_str(&format!(
            "{:<22} {:<18} {:>8} {:>8} {:>8} {:>7} {:>6} {:<22}\n",
            "Region", "Network", "G1", "G2", "G3", "z_mod", "P", "Cartographic Role"
        ));
        out.push_str(&"-".repeat(106));
        out.push('\n');
        let mut sorted = self.node_profiles.clone();
        sorted.sort_by(|a, b| b.g1.total_cmp(&a.g1));
        for n in sorted.iter().take(16) {
            out.push_str(&format!(
                "{:<22} {:<18} {:>+8.4} {:>+8.4} {:>+8.4} {:>+7.3} {:>6.3} {:<22}\n",
                n.region_id,
                n.network.chars().take(18).collect::<String>(),
                n.g1,
                n.g2,
                n.g3,
                n.within_module_z,
                n.participation_coeff,
                n.role_label
            ));
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::presets::all_presets;

    #[test]
    fn gradients_and_cartography_all_four_presets_are_finite_and_ordered() {
        for atlas in all_presets() {
            let rep = atlas.compute_gradients_and_cartography(0.0, 0.5);
            assert_eq!(rep.active_nodes, atlas.regions.len());
            assert_eq!(rep.node_profiles.len(), atlas.regions.len());
            assert!(
                rep.eigenvalues_top3[0] >= rep.eigenvalues_top3[1] - 1e-9
                    && rep.eigenvalues_top3[1] >= rep.eigenvalues_top3[2] - 1e-9,
                "top 3 diffusion eigenvalues must be non-increasing for {}",
                atlas.id
            );
            assert!(rep.variance_explained_pct.iter().all(|v| v.is_finite() && *v >= 0.0));
            assert!(rep.g1_span > 0.0 && rep.g1_span.is_finite());
            assert!(rep.mean_participation_coeff >= 0.0 && rep.mean_participation_coeff <= 1.0);
            for np in &rep.node_profiles {
                assert!(np.g1.is_finite() && np.g2.is_finite() && np.g3.is_finite());
                assert!(np.gradient_eccentricity.is_finite() && np.gradient_eccentricity >= 0.0);
                assert!(np.within_module_z.is_finite());
                assert!((0.0..=1.0).contains(&np.participation_coeff));
            }
            let csv = rep.to_csv();
            assert_eq!(csv.lines().count(), atlas.regions.len() + 1);
            assert!(rep.format_table().contains("Diffusion Map Gradients"));
        }
    }

    #[test]
    fn cartographic_role_classification_covers_all_seven_roles() {
        assert_eq!(CartographicRole::classify(0.0, 0.01), CartographicRole::R1UltraPeripheral);
        assert_eq!(CartographicRole::classify(0.5, 0.40), CartographicRole::R2Peripheral);
        assert_eq!(CartographicRole::classify(0.5, 0.70), CartographicRole::R3SatelliteConnector);
        assert_eq!(CartographicRole::classify(0.5, 0.85), CartographicRole::R4KinlessNonHub);
        assert_eq!(CartographicRole::classify(1.5, 0.20), CartographicRole::R5ProvincialHub);
        assert_eq!(CartographicRole::classify(1.5, 0.55), CartographicRole::R6ConnectorHub);
        assert_eq!(CartographicRole::classify(1.5, 0.85), CartographicRole::R7KinlessHub);
    }
}
