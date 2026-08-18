pub mod vrmc_node_constraint;
pub mod vrmc_spring_bone;
pub mod vrmc_vrm;

use crate::error::AppResult;
use crate::vrm::gltf::extensions::vrmc_spring_bone::VRMCSpringBone;
use crate::vrm::gltf::extensions::vrmc_vrm::VrmcVrm;
use anyhow::Context;
use bevy::gltf::Gltf;
use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize)]
pub struct VrmExtensions {
    #[serde(rename = "VRMC_vrm")]
    pub vrmc_vrm: VrmcVrm,

    #[serde(rename = "VRMC_springBone")]
    pub vrmc_spring_bone: Option<VRMCSpringBone>,
}

impl VrmExtensions {
    pub fn new(json: &serde_json::map::Map<String, serde_json::Value>) -> AppResult<Self> {
        Ok(Self {
            vrmc_vrm: serde_json::from_value(obtain_vrmc_vrm(json)?)?,
            vrmc_spring_bone: json
                .get("VRMC_springBone")
                .cloned()
                .map(|value| {
                    serde_json::from_value(value).context("Invalid VRMC_springBone extension")
                })
                .transpose()?,
        })
    }

    /// Creates a new [`VrmExtensions`] from the glTF asset.
    pub fn from_gltf(gltf: &Gltf) -> AppResult<Self> {
        Self::new(obtain_extensions(gltf)?)
    }

    /// Gets the name of the VRM avatar.
    ///
    /// Returns `None` if the name does not exist in the meta information.
    pub fn name(&self) -> Option<String> {
        self.vrmc_vrm.meta.as_ref()?.name.clone()
    }
}

/// Represents a node in the glTF file.
#[derive(Serialize, Deserialize, Clone, Debug, Copy)]
pub struct VrmNode {
    /// The index of the node in the glTF file.
    pub node: usize,
}

pub(crate) fn obtain_extensions(
    gltf: &Gltf
) -> AppResult<&serde_json::map::Map<String, serde_json::Value>> {
    gltf.source
        .as_ref()
        .and_then(|source| source.extensions())
        .context("Not found gltf extensions")
}

pub(crate) fn obtain_vrmc_vrm(
    json: &serde_json::map::Map<String, serde_json::Value>
) -> AppResult<serde_json::Value> {
    Ok(json
        .get("VRMC_vrm")
        .or_else(|| json.get("VRMC_vrm_animation"))
        .context("Not found VRMC_vrm or VRMC_vrm_animation")?
        .clone())
}

#[cfg(test)]
mod tests {
    use super::VrmExtensions;
    use serde_json::{Map, Value, json};

    fn extension_map(spring_bone: Option<Value>) -> Map<String, Value> {
        let mut extensions = Map::from_iter([(
            "VRMC_vrm".to_string(),
            json!({
                "expressions": null,
                "humanoid": { "humanBones": {} },
                "lookAt": null,
                "meta": null,
                "specVersion": "1.0"
            }),
        )]);
        if let Some(spring_bone) = spring_bone {
            extensions.insert("VRMC_springBone".to_string(), spring_bone);
        }
        extensions
    }

    #[test]
    fn absent_spring_bone_extension_is_optional() {
        let extensions = VrmExtensions::new(&extension_map(None)).unwrap();

        assert!(extensions.vrmc_spring_bone.is_none());
    }

    #[test]
    fn malformed_spring_bone_extension_returns_error() {
        let extensions = extension_map(Some(json!({
            "specVersion": "1.0",
            "colliders": null
        })));

        let error = VrmExtensions::new(&extensions)
            .err()
            .expect("malformed SpringBone must fail");
        assert!(error.to_string().contains("Invalid VRMC_springBone"));
    }
}
