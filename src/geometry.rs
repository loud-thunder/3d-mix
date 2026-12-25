use crate::project::{CurvedWrapMode, ShapeKind};
use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use std::f32::consts::{PI, TAU};

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct Vertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
}

#[derive(Clone, Debug)]
pub struct FaceGroup {
    pub label: String,
    pub index_start: u32,
    pub index_count: u32,
    pub surface_aspect: f32,
}

#[derive(Clone, Debug)]
pub struct MeshData {
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
    pub groups: Vec<FaceGroup>,
}

pub fn build_mesh(
    shape: ShapeKind,
    curved_segments_for_videos: usize,
    wrap_mode: CurvedWrapMode,
) -> MeshData {
    let video_slices = curved_segments_for_videos.max(1);
    match shape {
        ShapeKind::Cube => build_cube(),
        ShapeKind::Pyramid => build_pyramid(),
        ShapeKind::TriangularPrism => build_prism(3),
        ShapeKind::HexagonalPrism => build_prism(6),
        ShapeKind::Icosahedron => build_icosahedron(),
        ShapeKind::Sphere => build_sphere(28, 48, video_slices, wrap_mode),
        ShapeKind::Cylinder => build_cylinder(48, video_slices, wrap_mode),
    }
}

fn push_quad(
    mesh: &mut MeshData,
    label: impl Into<String>,
    p0: Vec3,
    p1: Vec3,
    p2: Vec3,
    p3: Vec3,
    surface_aspect: f32,
) {
    let n = (p1 - p0).cross(p2 - p0).normalize_or_zero();
    let base = mesh.vertices.len() as u32;
    let index_start = mesh.indices.len() as u32;

    mesh.vertices.extend_from_slice(&[
        Vertex {
            position: p0.to_array(),
            normal: n.to_array(),
            uv: [0.0, 1.0],
        },
        Vertex {
            position: p1.to_array(),
            normal: n.to_array(),
            uv: [1.0, 1.0],
        },
        Vertex {
            position: p2.to_array(),
            normal: n.to_array(),
            uv: [1.0, 0.0],
        },
        Vertex {
            position: p3.to_array(),
            normal: n.to_array(),
            uv: [0.0, 0.0],
        },
    ]);
    mesh.indices
        .extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);

    mesh.groups.push(FaceGroup {
        label: label.into(),
        index_start,
        index_count: 6,
        surface_aspect,
    });
}

#[allow(clippy::too_many_arguments)]
fn push_tri(
    mesh: &mut MeshData,
    label: impl Into<String>,
    p0: Vec3,
    p1: Vec3,
    p2: Vec3,
    uv0: [f32; 2],
    uv1: [f32; 2],
    uv2: [f32; 2],
    surface_aspect: f32,
) {
    let n = (p1 - p0).cross(p2 - p0).normalize_or_zero();
    let base = mesh.vertices.len() as u32;
    let index_start = mesh.indices.len() as u32;

    mesh.vertices.extend_from_slice(&[
        Vertex {
            position: p0.to_array(),
            normal: n.to_array(),
            uv: uv0,
        },
        Vertex {
            position: p1.to_array(),
            normal: n.to_array(),
            uv: uv1,
        },
        Vertex {
            position: p2.to_array(),
            normal: n.to_array(),
            uv: uv2,
        },
    ]);
    mesh.indices.extend_from_slice(&[base, base + 1, base + 2]);

    mesh.groups.push(FaceGroup {
        label: label.into(),
        index_start,
        index_count: 3,
        surface_aspect,
    });
}

fn build_cube() -> MeshData {
    let mut mesh = MeshData {
        vertices: Vec::new(),
        indices: Vec::new(),
        groups: Vec::new(),
    };
    let s = 1.0;

    // Front (+Z)
    push_quad(
        &mut mesh,
        "Front",
        Vec3::new(-s, -s, s),
        Vec3::new(s, -s, s),
        Vec3::new(s, s, s),
        Vec3::new(-s, s, s),
        1.0,
    );
    // Back (-Z)
    push_quad(
        &mut mesh,
        "Back",
        Vec3::new(s, -s, -s),
        Vec3::new(-s, -s, -s),
        Vec3::new(-s, s, -s),
        Vec3::new(s, s, -s),
        1.0,
    );
    // Right (+X)
    push_quad(
        &mut mesh,
        "Right",
        Vec3::new(s, -s, s),
        Vec3::new(s, -s, -s),
        Vec3::new(s, s, -s),
        Vec3::new(s, s, s),
        1.0,
    );
    // Left (-X)
    push_quad(
        &mut mesh,
        "Left",
        Vec3::new(-s, -s, -s),
        Vec3::new(-s, -s, s),
        Vec3::new(-s, s, s),
        Vec3::new(-s, s, -s),
        1.0,
    );
    // Top (+Y)
    push_quad(
        &mut mesh,
        "Top",
        Vec3::new(-s, s, s),
        Vec3::new(s, s, s),
        Vec3::new(s, s, -s),
        Vec3::new(-s, s, -s),
        1.0,
    );
    // Bottom (-Y)
    push_quad(
        &mut mesh,
        "Bottom",
        Vec3::new(-s, -s, -s),
        Vec3::new(s, -s, -s),
        Vec3::new(s, -s, s),
        Vec3::new(-s, -s, s),
        1.0,
    );
    mesh
}

fn build_pyramid() -> MeshData {
    let mut mesh = MeshData {
        vertices: Vec::new(),
        indices: Vec::new(),
        groups: Vec::new(),
    };
    let s = 1.1;
    let base_y = -0.85;
    let apex = Vec3::new(0.0, 1.15, 0.0);

    let b0 = Vec3::new(-s, base_y, s);
    let b1 = Vec3::new(s, base_y, s);
    let b2 = Vec3::new(s, base_y, -s);
    let b3 = Vec3::new(-s, base_y, -s);

    // Base facing down (-Y)
    push_quad(&mut mesh, "Base", b3, b2, b1, b0, 1.0);

    let slant_h = (Vec3::new(0.0, base_y, s) - apex).length();
    let aspect = (2.0 * s) / slant_h;

    push_tri(
        &mut mesh,
        "Side 1",
        b0,
        b1,
        apex,
        [0.0, 1.0],
        [1.0, 1.0],
        [0.5, 0.0],
        aspect,
    );
    push_tri(
        &mut mesh,
        "Side 2",
        b1,
        b2,
        apex,
        [0.0, 1.0],
        [1.0, 1.0],
        [0.5, 0.0],
        aspect,
    );
    push_tri(
        &mut mesh,
        "Side 3",
        b2,
        b3,
        apex,
        [0.0, 1.0],
        [1.0, 1.0],
        [0.5, 0.0],
        aspect,
    );
    push_tri(
        &mut mesh,
        "Side 4",
        b3,
        b0,
        apex,
        [0.0, 1.0],
        [1.0, 1.0],
        [0.5, 0.0],
        aspect,
    );
    mesh
}

fn build_prism(sides: usize) -> MeshData {
    let mut mesh = MeshData {
        vertices: Vec::new(),
        indices: Vec::new(),
        groups: Vec::new(),
    };
    let radius = 1.15;
    let half_h = 1.0;

    let ring = |y: f32| -> Vec<Vec3> {
        (0..sides)
            .map(|i| {
                let angle = (i as f32 / sides as f32) * TAU - PI * 0.5;
                Vec3::new(radius * angle.cos(), y, radius * angle.sin())
            })
            .collect()
    };

    let bottom = ring(-half_h);
    let top = ring(half_h);

    // Side faces
    let side_w = (bottom[1] - bottom[0]).length();
    let side_aspect = side_w / (2.0 * half_h);
    for i in 0..sides {
        let j = (i + 1) % sides;
        push_quad(
            &mut mesh,
            format!("Side {}", i + 1),
            bottom[j],
            bottom[i],
            top[i],
            top[j],
            side_aspect,
        );
    }

    // Top cap
    let top_center = Vec3::new(0.0, half_h, 0.0);
    let top_base = mesh.vertices.len() as u32;
    let top_index_start = mesh.indices.len() as u32;
    mesh.vertices.push(Vertex {
        position: top_center.to_array(),
        normal: [0.0, 1.0, 0.0],
        uv: [0.5, 0.5],
    });
    for p in &top {
        let u = 0.5 + p.x / (2.0 * radius);
        let v = 0.5 + p.z / (2.0 * radius);
        mesh.vertices.push(Vertex {
            position: p.to_array(),
            normal: [0.0, 1.0, 0.0],
            uv: [u, v],
        });
    }
    for i in 0..sides as u32 {
        let j = (i + 1) % sides as u32;
        mesh.indices
            .extend_from_slice(&[top_base, top_base + 1 + j, top_base + 1 + i]);
    }
    mesh.groups.push(FaceGroup {
        label: "Top Cap".into(),
        index_start: top_index_start,
        index_count: (sides * 3) as u32,
        surface_aspect: 1.0,
    });

    // Bottom cap
    let bot_center = Vec3::new(0.0, -half_h, 0.0);
    let bot_base = mesh.vertices.len() as u32;
    let bot_index_start = mesh.indices.len() as u32;
    mesh.vertices.push(Vertex {
        position: bot_center.to_array(),
        normal: [0.0, -1.0, 0.0],
        uv: [0.5, 0.5],
    });
    for p in &bottom {
        let u = 0.5 + p.x / (2.0 * radius);
        let v = 0.5 - p.z / (2.0 * radius);
        mesh.vertices.push(Vertex {
            position: p.to_array(),
            normal: [0.0, -1.0, 0.0],
            uv: [u, v],
        });
    }
    for i in 0..sides as u32 {
        let j = (i + 1) % sides as u32;
        mesh.indices
            .extend_from_slice(&[bot_base, bot_base + 1 + i, bot_base + 1 + j]);
    }
    mesh.groups.push(FaceGroup {
        label: "Bottom Cap".into(),
        index_start: bot_index_start,
        index_count: (sides * 3) as u32,
        surface_aspect: 1.0,
    });

    mesh
}

fn build_icosahedron() -> MeshData {
    let mut mesh = MeshData {
        vertices: Vec::new(),
        indices: Vec::new(),
        groups: Vec::new(),
    };
    let phi = (1.0 + 5.0_f32.sqrt()) * 0.5;
    let raw = [
        Vec3::new(-1.0, phi, 0.0),
        Vec3::new(1.0, phi, 0.0),
        Vec3::new(-1.0, -phi, 0.0),
        Vec3::new(1.0, -phi, 0.0),
        Vec3::new(0.0, -1.0, phi),
        Vec3::new(0.0, 1.0, phi),
        Vec3::new(0.0, -1.0, -phi),
        Vec3::new(0.0, 1.0, -phi),
        Vec3::new(phi, 0.0, -1.0),
        Vec3::new(phi, 0.0, 1.0),
        Vec3::new(-phi, 0.0, -1.0),
        Vec3::new(-phi, 0.0, 1.0),
    ];
    let verts: Vec<Vec3> = raw.iter().map(|v| v.normalize() * 1.25).collect();
    let faces: [[usize; 3]; 20] = [
        [0, 11, 5],
        [0, 5, 1],
        [0, 1, 7],
        [0, 7, 10],
        [0, 10, 11],
        [1, 5, 9],
        [5, 11, 4],
        [11, 10, 2],
        [10, 7, 6],
        [7, 1, 8],
        [3, 9, 4],
        [3, 4, 2],
        [3, 2, 6],
        [3, 6, 8],
        [3, 8, 9],
        [4, 9, 5],
        [2, 4, 11],
        [6, 2, 10],
        [8, 6, 7],
        [9, 8, 1],
    ];

    let tri_aspect = 2.0 / 3.0_f32.sqrt();
    for (i, &[a, b, c]) in faces.iter().enumerate() {
        push_tri(
            &mut mesh,
            format!("Face {}", i + 1),
            verts[a],
            verts[b],
            verts[c],
            [0.0, 1.0],
            [1.0, 1.0],
            [0.5, 0.0],
            tri_aspect,
        );
    }
    mesh
}

fn build_sphere(
    stacks: usize,
    slices: usize,
    video_segments: usize,
    wrap_mode: CurvedWrapMode,
) -> MeshData {
    let mut mesh = MeshData {
        vertices: Vec::new(),
        indices: Vec::new(),
        groups: Vec::new(),
    };
    let radius = 1.2;

    match wrap_mode {
        CurvedWrapMode::Tiles => {
            let slices_per_seg = (slices / video_segments).max(4);
            for seg in 0..video_segments {
                let u_start_angle = (seg as f32 / video_segments as f32) * TAU;
                let u_end_angle = ((seg + 1) as f32 / video_segments as f32) * TAU;
                let base_vertex = mesh.vertices.len() as u32;
                let index_start = mesh.indices.len() as u32;

                for st in 0..=stacks {
                    let v = st as f32 / stacks as f32;
                    let theta = v * PI;
                    let sin_t = theta.sin();
                    let cos_t = theta.cos();
                    for sl in 0..=slices_per_seg {
                        let u_local = sl as f32 / slices_per_seg as f32;
                        let phi = u_start_angle + u_local * (u_end_angle - u_start_angle);
                        let n = Vec3::new(sin_t * phi.cos(), cos_t, sin_t * phi.sin());
                        mesh.vertices.push(Vertex {
                            position: (n * radius).to_array(),
                            normal: n.to_array(),
                            uv: [1.0 - u_local, v],
                        });
                    }
                }

                let row = (slices_per_seg + 1) as u32;
                for st in 0..stacks as u32 {
                    for sl in 0..slices_per_seg as u32 {
                        let a = base_vertex + st * row + sl;
                        let b = a + 1;
                        let c = a + row;
                        let d = c + 1;
                        mesh.indices.extend_from_slice(&[a, c, b, b, c, d]);
                    }
                }

                let label = if video_segments == 1 {
                    "Surface".to_string()
                } else {
                    format!("Tile {}", seg + 1)
                };
                mesh.groups.push(FaceGroup {
                    label,
                    index_start,
                    index_count: (stacks * slices_per_seg * 6) as u32,
                    surface_aspect: (2.0 / video_segments as f32).max(0.25),
                });
            }
        }
        CurvedWrapMode::Bands => {
            let stacks_per_seg = (stacks / video_segments).max(2);
            for seg in 0..video_segments {
                let v_start = seg as f32 / video_segments as f32;
                let v_end = (seg + 1) as f32 / video_segments as f32;
                let base_vertex = mesh.vertices.len() as u32;
                let index_start = mesh.indices.len() as u32;

                for st in 0..=stacks_per_seg {
                    let v_local = st as f32 / stacks_per_seg as f32;
                    let theta = (v_start + v_local * (v_end - v_start)) * PI;
                    let sin_t = theta.sin();
                    let cos_t = theta.cos();
                    for sl in 0..=slices {
                        let u_local = sl as f32 / slices as f32;
                        let phi = u_local * TAU;
                        let n = Vec3::new(sin_t * phi.cos(), cos_t, sin_t * phi.sin());
                        mesh.vertices.push(Vertex {
                            position: (n * radius).to_array(),
                            normal: n.to_array(),
                            uv: [1.0 - u_local, v_local],
                        });
                    }
                }

                let row = (slices + 1) as u32;
                for st in 0..stacks_per_seg as u32 {
                    for sl in 0..slices as u32 {
                        let a = base_vertex + st * row + sl;
                        let b = a + 1;
                        let c = a + row;
                        let d = c + 1;
                        mesh.indices.extend_from_slice(&[a, c, b, b, c, d]);
                    }
                }

                let label = if video_segments == 1 {
                    "Surface".to_string()
                } else {
                    format!("Band {}", seg + 1)
                };
                mesh.groups.push(FaceGroup {
                    label,
                    index_start,
                    index_count: (stacks_per_seg * slices * 6) as u32,
                    surface_aspect: (2.0 * video_segments as f32).min(8.0),
                });
            }
        }
    }

    mesh
}

fn build_cylinder(
    segments: usize,
    video_segments: usize,
    wrap_mode: CurvedWrapMode,
) -> MeshData {
    let mut mesh = MeshData {
        vertices: Vec::new(),
        indices: Vec::new(),
        groups: Vec::new(),
    };
    let radius = 1.0;
    let half_h = 1.1;

    match wrap_mode {
        CurvedWrapMode::Tiles => {
            let segs_per_tile = (segments / video_segments).max(4);
            for tile in 0..video_segments {
                let a0 = (tile as f32 / video_segments as f32) * TAU;
                let a1 = ((tile + 1) as f32 / video_segments as f32) * TAU;
                let base_vertex = mesh.vertices.len() as u32;
                let index_start = mesh.indices.len() as u32;

                for i in 0..=segs_per_tile {
                    let u = i as f32 / segs_per_tile as f32;
                    let angle = a0 + u * (a1 - a0);
                    let nx = angle.cos();
                    let nz = angle.sin();
                    let n = [nx, 0.0, nz];
                    mesh.vertices.push(Vertex {
                        position: [radius * nx, -half_h, radius * nz],
                        normal: n,
                        uv: [1.0 - u, 1.0],
                    });
                    mesh.vertices.push(Vertex {
                        position: [radius * nx, half_h, radius * nz],
                        normal: n,
                        uv: [1.0 - u, 0.0],
                    });
                }

                for i in 0..segs_per_tile as u32 {
                    let bl = base_vertex + i * 2;
                    let tl = bl + 1;
                    let br = bl + 2;
                    let tr = bl + 3;
                    mesh.indices.extend_from_slice(&[bl, tl, br, br, tl, tr]);
                }

                let label = if video_segments == 1 {
                    "Body".to_string()
                } else {
                    format!("Tile {}", tile + 1)
                };
                let tile_w = (TAU * radius) / video_segments as f32;
                mesh.groups.push(FaceGroup {
                    label,
                    index_start,
                    index_count: (segs_per_tile * 6) as u32,
                    surface_aspect: tile_w / (2.0 * half_h),
                });
            }
        }
        CurvedWrapMode::Bands => {
            for band in 0..video_segments {
                let y_top = half_h - (band as f32 / video_segments as f32) * (2.0 * half_h);
                let y_bot =
                    half_h - ((band + 1) as f32 / video_segments as f32) * (2.0 * half_h);
                let base_vertex = mesh.vertices.len() as u32;
                let index_start = mesh.indices.len() as u32;

                for i in 0..=segments {
                    let u = i as f32 / segments as f32;
                    let angle = u * TAU;
                    let nx = angle.cos();
                    let nz = angle.sin();
                    let n = [nx, 0.0, nz];
                    mesh.vertices.push(Vertex {
                        position: [radius * nx, y_bot, radius * nz],
                        normal: n,
                        uv: [1.0 - u, 1.0],
                    });
                    mesh.vertices.push(Vertex {
                        position: [radius * nx, y_top, radius * nz],
                        normal: n,
                        uv: [1.0 - u, 0.0],
                    });
                }

                for i in 0..segments as u32 {
                    let bl = base_vertex + i * 2;
                    let tl = bl + 1;
                    let br = bl + 2;
                    let tr = bl + 3;
                    mesh.indices.extend_from_slice(&[bl, tl, br, br, tl, tr]);
                }

                let label = if video_segments == 1 {
                    "Body".to_string()
                } else {
                    format!("Band {}", band + 1)
                };
                let band_h = (2.0 * half_h) / video_segments as f32;
                mesh.groups.push(FaceGroup {
                    label,
                    index_start,
                    index_count: (segments * 6) as u32,
                    surface_aspect: (TAU * radius) / band_h,
                });
            }
        }
    }

    // Top cap
    let top_base = mesh.vertices.len() as u32;
    let top_index_start = mesh.indices.len() as u32;
    mesh.vertices.push(Vertex {
        position: [0.0, half_h, 0.0],
        normal: [0.0, 1.0, 0.0],
        uv: [0.5, 0.5],
    });
    for i in 0..segments {
        let angle = (i as f32 / segments as f32) * TAU;
        let x = angle.cos();
        let z = angle.sin();
        mesh.vertices.push(Vertex {
            position: [radius * x, half_h, radius * z],
            normal: [0.0, 1.0, 0.0],
            uv: [0.5 + 0.5 * x, 0.5 + 0.5 * z],
        });
    }
    for i in 0..segments as u32 {
        let j = (i + 1) % segments as u32;
        mesh.indices
            .extend_from_slice(&[top_base, top_base + 1 + j, top_base + 1 + i]);
    }
    mesh.groups.push(FaceGroup {
        label: "Top Cap".into(),
        index_start: top_index_start,
        index_count: (segments * 3) as u32,
        surface_aspect: 1.0,
    });

    // Bottom cap
    let bot_base = mesh.vertices.len() as u32;
    let bot_index_start = mesh.indices.len() as u32;
    mesh.vertices.push(Vertex {
        position: [0.0, -half_h, 0.0],
        normal: [0.0, -1.0, 0.0],
        uv: [0.5, 0.5],
    });
    for i in 0..segments {
        let angle = (i as f32 / segments as f32) * TAU;
        let x = angle.cos();
        let z = angle.sin();
        mesh.vertices.push(Vertex {
            position: [radius * x, -half_h, radius * z],
            normal: [0.0, -1.0, 0.0],
            uv: [0.5 + 0.5 * x, 0.5 - 0.5 * z],
        });
    }
    for i in 0..segments as u32 {
        let j = (i + 1) % segments as u32;
        mesh.indices
            .extend_from_slice(&[bot_base, bot_base + 1 + i, bot_base + 1 + j]);
    }
    mesh.groups.push(FaceGroup {
        label: "Bottom Cap".into(),
        index_start: bot_index_start,
        index_count: (segments * 3) as u32,
        surface_aspect: 1.0,
    });

    mesh
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_shapes_produce_valid_geometry() {
        for shape in ShapeKind::ALL {
            for &wrap in &[CurvedWrapMode::Tiles, CurvedWrapMode::Bands] {
                for &seg_count in &[1, 3] {
                    let mesh = build_mesh(shape, seg_count, wrap);
                    assert!(!mesh.vertices.is_empty(), "{shape:?} vertices empty");
                    assert!(!mesh.indices.is_empty(), "{shape:?} indices empty");
                    assert!(!mesh.groups.is_empty(), "{shape:?} groups empty");

                    let vert_count = mesh.vertices.len() as u32;
                    for &idx in &mesh.indices {
                        assert!(idx < vert_count, "{shape:?} index out of bounds");
                    }

                    for v in &mesh.vertices {
                        let n = Vec3::from_array(v.normal);
                        let len = n.length();
                        assert!(
                            (len - 1.0).abs() < 1e-3,
                            "{shape:?} normal not unit length: {len}"
                        );
                    }

                    let mut expected_start = 0u32;
                    for g in &mesh.groups {
                        assert_eq!(g.index_start, expected_start, "{shape:?} group gap");
                        assert!(g.index_count > 0 && g.index_count % 3 == 0);
                        expected_start += g.index_count;
                    }
                    assert_eq!(expected_start, mesh.indices.len() as u32);
                }
            }
        }
    }

    #[test]
    fn prism_triangles_face_outward() {
        for shape in [ShapeKind::TriangularPrism, ShapeKind::HexagonalPrism] {
            let mesh = build_mesh(shape, 1, CurvedWrapMode::Tiles);
            for tri in mesh.indices.chunks_exact(3) {
                let v0 = &mesh.vertices[tri[0] as usize];
                let v1 = &mesh.vertices[tri[1] as usize];
                let v2 = &mesh.vertices[tri[2] as usize];

                let p0 = Vec3::from_array(v0.position);
                let p1 = Vec3::from_array(v1.position);
                let p2 = Vec3::from_array(v2.position);

                let centroid = (p0 + p1 + p2) / 3.0;
                let geo_normal = (p1 - p0).cross(p2 - p0).normalize_or_zero();
                let vert_normal = Vec3::from_array(v0.normal);

                assert!(
                    geo_normal.dot(centroid) > 0.0,
                    "{shape:?} triangle has inward geometric normal: {geo_normal:?} at {centroid:?}"
                );
                assert!(
                    vert_normal.dot(centroid) > 0.0,
                    "{shape:?} triangle has inward vertex normal: {vert_normal:?} at {centroid:?}"
                );
            }
        }
    }
}
