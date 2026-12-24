use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum ShapeKind {
    #[default]
    Cube,
    Sphere,
    Cylinder,
    Pyramid,
    TriangularPrism,
    HexagonalPrism,
    Icosahedron,
}

impl ShapeKind {
    pub const ALL: [ShapeKind; 7] = [
        ShapeKind::Cube,
        ShapeKind::Sphere,
        ShapeKind::Cylinder,
        ShapeKind::Pyramid,
        ShapeKind::TriangularPrism,
        ShapeKind::HexagonalPrism,
        ShapeKind::Icosahedron,
    ];

    pub fn display_name(self) -> &'static str {
        match self {
            ShapeKind::Cube => "Cube",
            ShapeKind::Sphere => "Sphere",
            ShapeKind::Cylinder => "Cylinder",
            ShapeKind::Pyramid => "Pyramid",
            ShapeKind::TriangularPrism => "Triangular Prism",
            ShapeKind::HexagonalPrism => "Hexagonal Prism",
            ShapeKind::Icosahedron => "Icosahedron",
        }
    }

    pub fn is_curved(self) -> bool {
        matches!(self, ShapeKind::Sphere | ShapeKind::Cylinder)
    }

    pub fn default_face_count(self) -> usize {
        match self {
            ShapeKind::Cube => 6,
            ShapeKind::Sphere => 1,
            ShapeKind::Cylinder => 3, // Body + Top Cap + Bottom Cap
            ShapeKind::Pyramid => 5,
            ShapeKind::TriangularPrism => 5,
            ShapeKind::HexagonalPrism => 8,
            ShapeKind::Icosahedron => 20,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum FitMode {
    #[default]
    Cover,
    Contain,
    Stretch,
}

impl FitMode {
    pub fn as_u32(self) -> u32 {
        match self {
            FitMode::Cover => 0,
            FitMode::Contain => 1,
            FitMode::Stretch => 2,
        }
    }

    pub fn display_name(self) -> &'static str {
        match self {
            FitMode::Cover => "Cover",
            FitMode::Contain => "Contain",
            FitMode::Stretch => "Stretch",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum CurvedWrapMode {
    #[default]
    Tiles,
    Bands,
}

impl CurvedWrapMode {
    pub fn display_name(self) -> &'static str {
        match self {
            CurvedWrapMode::Tiles => "Side-by-side Tiles",
            CurvedWrapMode::Bands => "Horizontal Bands",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProjectFile {
    pub version: u32,
    pub shape: ShapeKind,
    pub fit_mode: FitMode,
    pub wrap_mode: CurvedWrapMode,
    pub auto_rotate: bool,
    pub videos: Vec<PathBuf>,
    pub face_assignments: Vec<Option<usize>>,
}

impl Default for ProjectFile {
    fn default() -> Self {
        Self {
            version: 1,
            shape: ShapeKind::Cube,
            fit_mode: FitMode::Cover,
            wrap_mode: CurvedWrapMode::Tiles,
            auto_rotate: true,
            videos: Vec::new(),
            face_assignments: vec![None; ShapeKind::Cube.default_face_count()],
        }
    }
}

pub fn auto_assign_faces(face_count: usize, video_count: usize) -> Vec<Option<usize>> {
    if video_count == 0 {
        vec![None; face_count]
    } else {
        (0..face_count).map(|i| Some(i % video_count)).collect()
    }
}

pub fn save_project(path: &Path, project: &ProjectFile) -> Result<(), String> {
    let json = serde_json::to_string_pretty(project)
        .map_err(|e| format!("Failed to serialize project: {e}"))?;
    fs::write(path, json)
        .map_err(|e| format!("Failed to write {}: {e}", path.display()))
}

pub fn load_project(path: &Path) -> Result<ProjectFile, String> {
    let contents = fs::read_to_string(path)
        .map_err(|e| format!("Failed to read {}: {e}", path.display()))?;
    serde_json::from_str::<ProjectFile>(&contents)
        .map_err(|e| format!("Failed to parse {}: {e}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auto_assign_cycles_correctly() {
        assert_eq!(auto_assign_faces(4, 0), vec![None, None, None, None]);
        assert_eq!(
            auto_assign_faces(4, 1),
            vec![Some(0), Some(0), Some(0), Some(0)]
        );
        assert_eq!(
            auto_assign_faces(5, 2),
            vec![Some(0), Some(1), Some(0), Some(1), Some(0)]
        );
        assert_eq!(
            auto_assign_faces(3, 5),
            vec![Some(0), Some(1), Some(2)]
        );
    }

    #[test]
    fn project_file_round_trips_json() {
        let project = ProjectFile {
            version: 1,
            shape: ShapeKind::HexagonalPrism,
            fit_mode: FitMode::Contain,
            wrap_mode: CurvedWrapMode::Bands,
            auto_rotate: false,
            videos: vec![PathBuf::from("a.mp4"), PathBuf::from("b.mov")],
            face_assignments: vec![Some(0), Some(1), Some(0), None],
        };
        let json = serde_json::to_string(&project).expect("serialize");
        let decoded: ProjectFile = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(decoded.shape, ShapeKind::HexagonalPrism);
        assert_eq!(decoded.fit_mode, FitMode::Contain);
        assert_eq!(decoded.wrap_mode, CurvedWrapMode::Bands);
        assert!(!decoded.auto_rotate);
        assert_eq!(decoded.videos.len(), 2);
        assert_eq!(decoded.face_assignments, vec![Some(0), Some(1), Some(0), None]);
    }
}
