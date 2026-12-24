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

pub const DEFAULT_CAMERA_DISTANCE: f32 = 4.2;
pub const MIN_CAMERA_DISTANCE: f32 = 1.8;
pub const MAX_CAMERA_DISTANCE: f32 = 12.0;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct LightingSettings {
    pub ambient: f32,
    pub diffuse: f32,
    pub azimuth_deg: f32,
    pub elevation_deg: f32,
    pub specular_strength: f32,
    pub shininess: f32,
    pub light_color: [f32; 3],
}

impl Default for LightingSettings {
    fn default() -> Self {
        Self {
            ambient: 0.72,
            diffuse: 0.28,
            azimuth_deg: 36.87,
            elevation_deg: 45.0,
            specular_strength: 0.2,
            shininess: 32.0,
            light_color: [1.0, 1.0, 1.0],
        }
    }
}

impl LightingSettings {
    pub fn direction(&self) -> [f32; 3] {
        let az = self.azimuth_deg.to_radians();
        let el = self.elevation_deg.to_radians();
        let cos_el = el.cos();
        [cos_el * az.sin(), el.sin(), cos_el * az.cos()]
    }
}

fn default_camera_distance() -> f32 {
    DEFAULT_CAMERA_DISTANCE
}

fn default_bg_brightness() -> f32 {
    1.0
}

fn default_bg_zoom() -> f32 {
    1.0
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum SpinDirection {
    Left,
    #[default]
    Right,
}

impl SpinDirection {
    pub fn sign(self) -> f32 {
        match self {
            SpinDirection::Left => -1.0,
            SpinDirection::Right => 1.0,
        }
    }

    pub fn display_name(self) -> &'static str {
        match self {
            SpinDirection::Left => "Left",
            SpinDirection::Right => "Right",
        }
    }
}

pub const DEFAULT_SPIN_SPEED: f32 = 0.45;

fn default_spin_speed() -> f32 {
    DEFAULT_SPIN_SPEED
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum BackgroundKind {
    #[default]
    None,
    Image,
    Video,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProjectFile {
    pub version: u32,
    pub shape: ShapeKind,
    pub fit_mode: FitMode,
    pub wrap_mode: CurvedWrapMode,
    pub auto_rotate: bool,
    #[serde(default = "default_spin_speed")]
    pub auto_rotate_speed: f32,
    #[serde(default)]
    pub auto_rotate_direction: SpinDirection,
    #[serde(default)]
    pub inside_view: bool,
    #[serde(default = "default_camera_distance")]
    pub camera_distance: f32,
    #[serde(default)]
    pub lighting: LightingSettings,
    #[serde(default)]
    pub background_kind: BackgroundKind,
    #[serde(default)]
    pub background_path: Option<PathBuf>,
    #[serde(default = "default_bg_brightness")]
    pub background_brightness: f32,
    #[serde(default = "default_bg_zoom")]
    pub background_zoom: f32,
    #[serde(default)]
    pub spin_hdr: bool,
    #[serde(default = "default_spin_speed")]
    pub hdr_spin_speed: f32,
    #[serde(default)]
    pub hdr_spin_direction: SpinDirection,
    #[serde(default)]
    pub spin_hdr_y: bool,
    #[serde(default = "default_spin_speed")]
    pub hdr_spin_y_speed: f32,
    #[serde(default)]
    pub hdr_spin_y_direction: SpinDirection,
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
            auto_rotate_speed: DEFAULT_SPIN_SPEED,
            auto_rotate_direction: SpinDirection::Right,
            inside_view: false,
            camera_distance: DEFAULT_CAMERA_DISTANCE,
            lighting: LightingSettings::default(),
            background_kind: BackgroundKind::None,
            background_path: None,
            background_brightness: 1.0,
            background_zoom: 1.0,
            spin_hdr: false,
            hdr_spin_speed: DEFAULT_SPIN_SPEED,
            hdr_spin_direction: SpinDirection::Right,
            spin_hdr_y: false,
            hdr_spin_y_speed: DEFAULT_SPIN_SPEED,
            hdr_spin_y_direction: SpinDirection::Right,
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
        let lighting = LightingSettings {
            ambient: 0.5,
            diffuse: 0.8,
            azimuth_deg: -45.0,
            elevation_deg: 30.0,
            specular_strength: 0.6,
            shininess: 64.0,
            light_color: [1.0, 0.9, 0.8],
        };
        let project = ProjectFile {
            version: 1,
            shape: ShapeKind::HexagonalPrism,
            fit_mode: FitMode::Contain,
            wrap_mode: CurvedWrapMode::Bands,
            auto_rotate: false,
            auto_rotate_speed: 1.2,
            auto_rotate_direction: SpinDirection::Left,
            inside_view: true,
            camera_distance: 6.5,
            lighting,
            background_kind: BackgroundKind::Image,
            background_path: Some(PathBuf::from("sky.hdr")),
            background_brightness: 1.0,
            background_zoom: 1.5,
            spin_hdr: true,
            hdr_spin_speed: 0.8,
            hdr_spin_direction: SpinDirection::Left,
            spin_hdr_y: true,
            hdr_spin_y_speed: 0.6,
            hdr_spin_y_direction: SpinDirection::Left,
            videos: vec![PathBuf::from("a.mp4"), PathBuf::from("b.mov")],
            face_assignments: vec![Some(0), Some(1), Some(0), None],
        };
        let json = serde_json::to_string(&project).expect("serialize");
        let decoded: ProjectFile = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(decoded.shape, ShapeKind::HexagonalPrism);
        assert_eq!(decoded.fit_mode, FitMode::Contain);
        assert_eq!(decoded.wrap_mode, CurvedWrapMode::Bands);
        assert!(!decoded.auto_rotate);
        assert!((decoded.auto_rotate_speed - 1.2).abs() < 1e-5);
        assert_eq!(decoded.auto_rotate_direction, SpinDirection::Left);
        assert!(decoded.spin_hdr);
        assert!((decoded.background_zoom - 1.5).abs() < 1e-5);
        assert!((decoded.hdr_spin_speed - 0.8).abs() < 1e-5);
        assert_eq!(decoded.hdr_spin_direction, SpinDirection::Left);
        assert!(decoded.spin_hdr_y);
        assert!((decoded.hdr_spin_y_speed - 0.6).abs() < 1e-5);
        assert_eq!(decoded.hdr_spin_y_direction, SpinDirection::Left);
        assert!(decoded.inside_view);
        assert!((decoded.camera_distance - 6.5).abs() < 1e-5);
        assert_eq!(decoded.lighting, lighting);
        assert_eq!(decoded.videos.len(), 2);
        assert_eq!(decoded.face_assignments, vec![Some(0), Some(1), Some(0), None]);
    }

    #[test]
    fn project_file_defaults_missing_camera_and_lighting() {
        let legacy_json = r#"{
            "version": 1,
            "shape": "Cube",
            "fit_mode": "Cover",
            "wrap_mode": "Tiles",
            "auto_rotate": true,
            "videos": [],
            "face_assignments": [null, null, null, null, null, null]
        }"#;
        let decoded: ProjectFile = serde_json::from_str(legacy_json).expect("deserialize legacy");
        assert!((decoded.camera_distance - DEFAULT_CAMERA_DISTANCE).abs() < 1e-5);
        assert_eq!(decoded.lighting, LightingSettings::default());
        assert!((decoded.auto_rotate_speed - DEFAULT_SPIN_SPEED).abs() < 1e-5);
        assert_eq!(decoded.auto_rotate_direction, SpinDirection::Right);
        assert!((decoded.hdr_spin_speed - DEFAULT_SPIN_SPEED).abs() < 1e-5);
        assert_eq!(decoded.hdr_spin_direction, SpinDirection::Right);
        assert!(!decoded.spin_hdr_y);
        assert!((decoded.background_zoom - 1.0).abs() < 1e-5);
        assert!((decoded.hdr_spin_y_speed - DEFAULT_SPIN_SPEED).abs() < 1e-5);
        assert_eq!(decoded.hdr_spin_y_direction, SpinDirection::Right);
    }
}
