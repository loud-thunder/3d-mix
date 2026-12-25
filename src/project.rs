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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum ToneMappingMode {
    #[default]
    None,
    AcesFilmic,
    Reinhard,
    Agx,
}

impl ToneMappingMode {
    pub const ALL: [ToneMappingMode; 4] = [
        ToneMappingMode::None,
        ToneMappingMode::AcesFilmic,
        ToneMappingMode::Reinhard,
        ToneMappingMode::Agx,
    ];

    pub fn display_name(self) -> &'static str {
        match self {
            ToneMappingMode::None => "None",
            ToneMappingMode::AcesFilmic => "ACES Filmic",
            ToneMappingMode::Reinhard => "Reinhard",
            ToneMappingMode::Agx => "AgX",
        }
    }

    pub fn as_u32(self) -> u32 {
        match self {
            ToneMappingMode::None => 0,
            ToneMappingMode::AcesFilmic => 1,
            ToneMappingMode::Reinhard => 2,
            ToneMappingMode::Agx => 3,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct EffectsSettings {
    pub bloom_enabled: bool,
    pub bloom_threshold: f32,
    pub bloom_intensity: f32,
    pub bloom_radius: f32,
    pub blur_enabled: bool,
    pub blur_strength: f32,
    pub tone_mapping: ToneMappingMode,
    pub exposure: f32,
}

impl Default for EffectsSettings {
    fn default() -> Self {
        Self {
            bloom_enabled: false,
            bloom_threshold: 1.0,
            bloom_intensity: 0.6,
            bloom_radius: 0.7,
            blur_enabled: false,
            blur_strength: 0.0,
            tone_mapping: ToneMappingMode::None,
            exposure: 0.0,
        }
    }
}

fn default_camera_distance() -> f32 {
    DEFAULT_CAMERA_DISTANCE
}

fn default_bg_brightness() -> f32 {
    1.0
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum OscillationCurve {
    #[default]
    Sine,
    Linear,
}

impl OscillationCurve {
    pub fn display_name(self) -> &'static str {
        match self {
            OscillationCurve::Sine => "Sine",
            OscillationCurve::Linear => "Linear",
        }
    }
}

pub fn oscillate_angle(phase: f32, min_deg: f32, max_deg: f32, curve: OscillationCurve) -> f32 {
    let (lo, hi) = (
        min_deg.min(max_deg).to_radians(),
        min_deg.max(max_deg).to_radians(),
    );
    let t = match curve {
        OscillationCurve::Sine => 0.5 + 0.5 * phase.sin(),
        OscillationCurve::Linear => {
            let u = (phase / std::f32::consts::TAU).rem_euclid(1.0);
            if u < 0.5 {
                u * 2.0
            } else {
                2.0 - u * 2.0
            }
        }
    };
    lo + (hi - lo) * t
}

fn default_osc_x_min() -> f32 {
    -90.0
}

fn default_osc_x_max() -> f32 {
    90.0
}

fn default_osc_y_min() -> f32 {
    -45.0
}

fn default_osc_y_max() -> f32 {
    45.0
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
    pub auto_rotate_y: bool,
    #[serde(default = "default_spin_speed")]
    pub auto_rotate_y_speed: f32,
    #[serde(default)]
    pub auto_rotate_y_direction: SpinDirection,
    #[serde(default)]
    pub obj_oscillate_x: bool,
    #[serde(default = "default_osc_x_min")]
    pub obj_oscillate_x_min_deg: f32,
    #[serde(default = "default_osc_x_max")]
    pub obj_oscillate_x_max_deg: f32,
    #[serde(default)]
    pub obj_oscillate_x_curve: OscillationCurve,
    #[serde(default)]
    pub obj_oscillate_y: bool,
    #[serde(default = "default_osc_y_min")]
    pub obj_oscillate_y_min_deg: f32,
    #[serde(default = "default_osc_y_max")]
    pub obj_oscillate_y_max_deg: f32,
    #[serde(default)]
    pub obj_oscillate_y_curve: OscillationCurve,
    #[serde(default)]
    pub inside_view: bool,
    #[serde(default = "default_camera_distance")]
    pub camera_distance: f32,
    #[serde(default)]
    pub lighting: LightingSettings,
    #[serde(default)]
    pub effects: EffectsSettings,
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
    #[serde(default)]
    pub hdr_oscillate_x: bool,
    #[serde(default = "default_osc_x_min")]
    pub hdr_oscillate_x_min_deg: f32,
    #[serde(default = "default_osc_x_max")]
    pub hdr_oscillate_x_max_deg: f32,
    #[serde(default)]
    pub hdr_oscillate_x_curve: OscillationCurve,
    #[serde(default)]
    pub hdr_oscillate_y: bool,
    #[serde(default = "default_osc_y_min")]
    pub hdr_oscillate_y_min_deg: f32,
    #[serde(default = "default_osc_y_max")]
    pub hdr_oscillate_y_max_deg: f32,
    #[serde(default)]
    pub hdr_oscillate_y_curve: OscillationCurve,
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
            auto_rotate_y: false,
            auto_rotate_y_speed: DEFAULT_SPIN_SPEED,
            auto_rotate_y_direction: SpinDirection::Right,
            obj_oscillate_x: false,
            obj_oscillate_x_min_deg: default_osc_x_min(),
            obj_oscillate_x_max_deg: default_osc_x_max(),
            obj_oscillate_x_curve: OscillationCurve::Sine,
            obj_oscillate_y: false,
            obj_oscillate_y_min_deg: default_osc_y_min(),
            obj_oscillate_y_max_deg: default_osc_y_max(),
            obj_oscillate_y_curve: OscillationCurve::Sine,
            inside_view: false,
            camera_distance: DEFAULT_CAMERA_DISTANCE,
            lighting: LightingSettings::default(),
            effects: EffectsSettings::default(),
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
            hdr_oscillate_x: false,
            hdr_oscillate_x_min_deg: default_osc_x_min(),
            hdr_oscillate_x_max_deg: default_osc_x_max(),
            hdr_oscillate_x_curve: OscillationCurve::Sine,
            hdr_oscillate_y: false,
            hdr_oscillate_y_min_deg: default_osc_y_min(),
            hdr_oscillate_y_max_deg: default_osc_y_max(),
            hdr_oscillate_y_curve: OscillationCurve::Sine,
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
            auto_rotate_y: true,
            auto_rotate_y_speed: 0.9,
            auto_rotate_y_direction: SpinDirection::Left,
            obj_oscillate_x: true,
            obj_oscillate_x_min_deg: -75.0,
            obj_oscillate_x_max_deg: 75.0,
            obj_oscillate_x_curve: OscillationCurve::Linear,
            obj_oscillate_y: true,
            obj_oscillate_y_min_deg: -35.0,
            obj_oscillate_y_max_deg: 35.0,
            obj_oscillate_y_curve: OscillationCurve::Sine,
            inside_view: true,
            camera_distance: 6.5,
            lighting,
            effects: EffectsSettings {
                bloom_enabled: true,
                bloom_threshold: 0.85,
                bloom_intensity: 1.25,
                bloom_radius: 0.6,
                blur_enabled: true,
                blur_strength: 0.35,
                tone_mapping: ToneMappingMode::AcesFilmic,
                exposure: 0.5,
            },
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
            hdr_oscillate_x: true,
            hdr_oscillate_x_min_deg: -60.0,
            hdr_oscillate_x_max_deg: 60.0,
            hdr_oscillate_x_curve: OscillationCurve::Linear,
            hdr_oscillate_y: true,
            hdr_oscillate_y_min_deg: -30.0,
            hdr_oscillate_y_max_deg: 30.0,
            hdr_oscillate_y_curve: OscillationCurve::Sine,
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
        assert!(decoded.auto_rotate_y);
        assert!((decoded.auto_rotate_y_speed - 0.9).abs() < 1e-5);
        assert_eq!(decoded.auto_rotate_y_direction, SpinDirection::Left);
        assert!(decoded.obj_oscillate_x);
        assert!((decoded.obj_oscillate_x_min_deg - (-75.0)).abs() < 1e-5);
        assert!((decoded.obj_oscillate_x_max_deg - 75.0).abs() < 1e-5);
        assert_eq!(decoded.obj_oscillate_x_curve, OscillationCurve::Linear);
        assert!(decoded.obj_oscillate_y);
        assert!((decoded.obj_oscillate_y_min_deg - (-35.0)).abs() < 1e-5);
        assert!((decoded.obj_oscillate_y_max_deg - 35.0).abs() < 1e-5);
        assert_eq!(decoded.obj_oscillate_y_curve, OscillationCurve::Sine);
        assert!(decoded.spin_hdr);
        assert!((decoded.background_zoom - 1.5).abs() < 1e-5);
        assert!((decoded.hdr_spin_speed - 0.8).abs() < 1e-5);
        assert_eq!(decoded.hdr_spin_direction, SpinDirection::Left);
        assert!(decoded.spin_hdr_y);
        assert!((decoded.hdr_spin_y_speed - 0.6).abs() < 1e-5);
        assert_eq!(decoded.hdr_spin_y_direction, SpinDirection::Left);
        assert!(decoded.hdr_oscillate_x);
        assert!((decoded.hdr_oscillate_x_min_deg - (-60.0)).abs() < 1e-5);
        assert!((decoded.hdr_oscillate_x_max_deg - 60.0).abs() < 1e-5);
        assert_eq!(decoded.hdr_oscillate_x_curve, OscillationCurve::Linear);
        assert!(decoded.hdr_oscillate_y);
        assert!((decoded.hdr_oscillate_y_min_deg - (-30.0)).abs() < 1e-5);
        assert!((decoded.hdr_oscillate_y_max_deg - 30.0).abs() < 1e-5);
        assert_eq!(decoded.hdr_oscillate_y_curve, OscillationCurve::Sine);
        assert!(decoded.inside_view);
        assert!((decoded.camera_distance - 6.5).abs() < 1e-5);
        assert_eq!(decoded.lighting, lighting);
        assert!(decoded.effects.bloom_enabled);
        assert!((decoded.effects.bloom_threshold - 0.85).abs() < 1e-5);
        assert!((decoded.effects.bloom_intensity - 1.25).abs() < 1e-5);
        assert!((decoded.effects.bloom_radius - 0.6).abs() < 1e-5);
        assert!(decoded.effects.blur_enabled);
        assert!((decoded.effects.blur_strength - 0.35).abs() < 1e-5);
        assert_eq!(decoded.effects.tone_mapping, ToneMappingMode::AcesFilmic);
        assert!((decoded.effects.exposure - 0.5).abs() < 1e-5);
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
        assert_eq!(decoded.effects, EffectsSettings::default());
        assert!((decoded.auto_rotate_speed - DEFAULT_SPIN_SPEED).abs() < 1e-5);
        assert_eq!(decoded.auto_rotate_direction, SpinDirection::Right);
        assert!(!decoded.auto_rotate_y);
        assert!((decoded.auto_rotate_y_speed - DEFAULT_SPIN_SPEED).abs() < 1e-5);
        assert_eq!(decoded.auto_rotate_y_direction, SpinDirection::Right);
        assert!(!decoded.obj_oscillate_x);
        assert!((decoded.obj_oscillate_x_min_deg - (-90.0)).abs() < 1e-5);
        assert!((decoded.obj_oscillate_x_max_deg - 90.0).abs() < 1e-5);
        assert_eq!(decoded.obj_oscillate_x_curve, OscillationCurve::Sine);
        assert!(!decoded.obj_oscillate_y);
        assert!((decoded.obj_oscillate_y_min_deg - (-45.0)).abs() < 1e-5);
        assert!((decoded.obj_oscillate_y_max_deg - 45.0).abs() < 1e-5);
        assert_eq!(decoded.obj_oscillate_y_curve, OscillationCurve::Sine);
        assert!((decoded.hdr_spin_speed - DEFAULT_SPIN_SPEED).abs() < 1e-5);
        assert_eq!(decoded.hdr_spin_direction, SpinDirection::Right);
        assert!(!decoded.spin_hdr_y);
        assert!((decoded.background_zoom - 1.0).abs() < 1e-5);
        assert!((decoded.hdr_spin_y_speed - DEFAULT_SPIN_SPEED).abs() < 1e-5);
        assert_eq!(decoded.hdr_spin_y_direction, SpinDirection::Right);
        assert!(!decoded.hdr_oscillate_x);
        assert!((decoded.hdr_oscillate_x_min_deg - (-90.0)).abs() < 1e-5);
        assert!((decoded.hdr_oscillate_x_max_deg - 90.0).abs() < 1e-5);
        assert_eq!(decoded.hdr_oscillate_x_curve, OscillationCurve::Sine);
        assert!(!decoded.hdr_oscillate_y);
        assert!((decoded.hdr_oscillate_y_min_deg - (-45.0)).abs() < 1e-5);
        assert!((decoded.hdr_oscillate_y_max_deg - 45.0).abs() < 1e-5);
        assert_eq!(decoded.hdr_oscillate_y_curve, OscillationCurve::Sine);
    }

    #[test]
    fn oscillate_angle_sine_and_linear_bounds() {
        let tau = std::f32::consts::TAU;
        // Sine: phase 0 -> mid, PI/2 -> max, 3PI/2 -> min
        let mid = oscillate_angle(0.0, -90.0, 90.0, OscillationCurve::Sine);
        assert!(mid.abs() < 1e-5);
        let hi = oscillate_angle(std::f32::consts::FRAC_PI_2, -90.0, 90.0, OscillationCurve::Sine);
        assert!((hi - 90.0f32.to_radians()).abs() < 1e-5);
        let lo = oscillate_angle(3.0 * std::f32::consts::FRAC_PI_2, -90.0, 90.0, OscillationCurve::Sine);
        assert!((lo - (-90.0f32).to_radians()).abs() < 1e-5);

        // Linear: phase 0 -> min, TAU/2 -> max, TAU -> min; swapped bounds still order correctly
        let l0 = oscillate_angle(0.0, 60.0, -60.0, OscillationCurve::Linear);
        assert!((l0 - (-60.0f32).to_radians()).abs() < 1e-5);
        let l_mid = oscillate_angle(tau * 0.5, 60.0, -60.0, OscillationCurve::Linear);
        assert!((l_mid - 60.0f32.to_radians()).abs() < 1e-5);
        let l_end = oscillate_angle(tau, 60.0, -60.0, OscillationCurve::Linear);
        assert!((l_end - (-60.0f32).to_radians()).abs() < 1e-5);
    }
}
