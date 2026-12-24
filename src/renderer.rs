use crate::geometry::{MeshData, Vertex};
use crate::project::{FitMode, LightingSettings};
use crate::video::DecodedFrame;
use bytemuck::{Pod, Zeroable};
use eframe::egui_wgpu::{self, wgpu};
use eframe::egui;
use glam::{Mat4, Vec3};
use std::collections::HashMap;
use std::sync::Arc;
use wgpu::util::DeviceExt;

const SHADER_WGSL: &str = r#"
struct SceneUniform {
    mvp: mat4x4<f32>,
    model: mat4x4<f32>,
    camera_pos: vec4<f32>,
    light_dir: vec4<f32>,
    light_color: vec4<f32>,   // rgb = color, a = specular_strength
    light_params: vec4<f32>,  // x = ambient, y = diffuse, z = shininess, w = unused
};

struct GroupUniform {
    video_aspect: f32,
    surface_aspect: f32,
    fit_mode: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> scene: SceneUniform;
@group(1) @binding(0) var<uniform> grp: GroupUniform;
@group(2) @binding(0) var tex: texture_2d<f32>;
@group(2) @binding(1) var samp: sampler;

struct VertexIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
};

struct VertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_normal: vec3<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) world_pos: vec3<f32>,
};

@vertex
fn vs_main(in: VertexIn) -> VertexOut {
    var out: VertexOut;
    let wp = scene.model * vec4<f32>(in.position, 1.0);
    out.clip_pos = scene.mvp * vec4<f32>(in.position, 1.0);
    out.world_normal = (scene.model * vec4<f32>(in.normal, 0.0)).xyz;
    out.uv = in.uv;
    out.world_pos = wp.xyz;
    return out;
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    var uv = in.uv;
    let va = max(grp.video_aspect, 0.01);
    let sa = max(grp.surface_aspect, 0.01);
    var in_bounds = true;

    if (grp.fit_mode == 0u) {
        // Cover (crop-to-fill)
        if (va > sa) {
            let scale = sa / va;
            uv.x = (uv.x - 0.5) * scale + 0.5;
        } else {
            let scale = va / sa;
            uv.y = (uv.y - 0.5) * scale + 0.5;
        }
    } else if (grp.fit_mode == 1u) {
        // Contain (letterbox)
        if (va > sa) {
            let scale = va / sa;
            uv.y = (uv.y - 0.5) * scale + 0.5;
        } else {
            let scale = sa / va;
            uv.x = (uv.x - 0.5) * scale + 0.5;
        }
        in_bounds = uv.x >= 0.0 && uv.x <= 1.0 && uv.y >= 0.0 && uv.y <= 1.0;
    }

    var base_color = vec3<f32>(0.08, 0.09, 0.11);
    if (in_bounds) {
        base_color = textureSample(tex, samp, clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0))).rgb;
    }

    var n = normalize(in.world_normal);
    if (scene.light_params.w > 0.5) {
        n = -n;
    }
    let l = normalize(scene.light_dir.xyz);
    let v = normalize(scene.camera_pos.xyz - in.world_pos);
    let h = normalize(l + v);
    let diff = max(dot(n, l), 0.0);
    let spec = pow(max(dot(n, h), 0.0), max(scene.light_params.z, 1.0));
    let ambient = scene.light_params.x;
    let diffuse = scene.light_params.y * diff;
    let specular = scene.light_color.a * spec;
    let lit = base_color * (ambient + diffuse * scene.light_color.rgb)
            + scene.light_color.rgb * specular;
    return vec4<f32>(lit, 1.0);
}
"#;

const BG_SHADER_WGSL: &str = r#"
struct BgUniform {
    tex_aspect: f32,
    viewport_aspect: f32,
    brightness: f32,
    offset_u: f32,
    offset_v: f32,
    zoom: f32,
    _pad0: f32,
    _pad1: f32,
};

@group(0) @binding(0) var<uniform> bg: BgUniform;
@group(1) @binding(0) var bg_tex: texture_2d<f32>;
@group(1) @binding(1) var bg_samp: sampler;

struct BgOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_bg(@builtin(vertex_index) vid: u32) -> BgOut {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    var out: BgOut;
    let p = pos[vid];
    out.clip_pos = vec4<f32>(p.x, p.y, 0.99999, 1.0);
    out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return out;
}

@fragment
fn fs_bg(in: BgOut) -> @location(0) vec4<f32> {
    var uv = in.uv;
    let ta = max(bg.tex_aspect, 0.01);
    let va = max(bg.viewport_aspect, 0.01);
    // Cover fit so the background fills the viewport cleanly.
    if (ta > va) {
        let scale = va / ta;
        uv.x = (uv.x - 0.5) * scale + 0.5;
    } else {
        let scale = ta / va;
        uv.y = (uv.y - 0.5) * scale + 0.5;
    }
    let z = max(bg.zoom, 0.001);
    uv = (uv - 0.5) / z + 0.5;
    uv.x = fract(uv.x + bg.offset_u);
    uv.y = fract(uv.y + bg.offset_v);
    let color = textureSample(bg_tex, bg_samp, vec2<f32>(uv.x, uv.y));
    return vec4<f32>(color.rgb * bg.brightness, 1.0);
}
"#;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BgUniform {
    tex_aspect: f32,
    viewport_aspect: f32,
    brightness: f32,
    offset_u: f32,
    offset_v: f32,
    zoom: f32,
    _pad: [f32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct SceneUniform {
    pub mvp: [[f32; 4]; 4],
    pub model: [[f32; 4]; 4],
    pub camera_pos: [f32; 4],
    pub light_dir: [f32; 4],
    pub light_color: [f32; 4],
    pub light_params: [f32; 4],
}

pub fn build_scene_uniform(
    yaw: f32,
    pitch: f32,
    camera_distance: f32,
    aspect: f32,
    lighting: &LightingSettings,
    inside_view: bool,
) -> SceneUniform {
    let model = Mat4::from_rotation_x(pitch) * Mat4::from_rotation_y(yaw);
    let (cam, view, proj) = if inside_view {
        let cam = Vec3::ZERO;
        let view = Mat4::look_at_rh(cam, Vec3::new(0.0, 0.0, -1.0), Vec3::Y);
        let proj = Mat4::perspective_rh(75.0_f32.to_radians(), aspect.max(0.01), 0.05, 100.0);
        (cam, view, proj)
    } else {
        let cam = Vec3::new(0.0, 0.0, camera_distance.max(0.5));
        let view = Mat4::look_at_rh(cam, Vec3::ZERO, Vec3::Y);
        let proj = Mat4::perspective_rh(45.0_f32.to_radians(), aspect.max(0.01), 0.1, 100.0);
        (cam, view, proj)
    };
    let mvp = proj * view * model;
    let dir = Vec3::from_array(lighting.direction()).normalize_or_zero();
    SceneUniform {
        mvp: mvp.to_cols_array_2d(),
        model: model.to_cols_array_2d(),
        camera_pos: [cam.x, cam.y, cam.z, 1.0],
        light_dir: [dir.x, dir.y, dir.z, 0.0],
        light_color: [
            lighting.light_color[0],
            lighting.light_color[1],
            lighting.light_color[2],
            lighting.specular_strength,
        ],
        light_params: [
            lighting.ambient,
            lighting.diffuse,
            lighting.shininess,
            if inside_view { 1.0 } else { 0.0 },
        ],
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GroupUniform {
    video_aspect: f32,
    surface_aspect: f32,
    fit_mode: u32,
    _pad: u32,
}

#[derive(Clone)]
pub struct DrawGroupSpec {
    pub index_start: u32,
    pub index_count: u32,
    pub video_id: Option<u64>,
    pub video_aspect: f32,
    pub surface_aspect: f32,
}

pub struct FrameUpdate {
    pub video_id: u64,
    pub frame: DecodedFrame,
}

struct GpuVideoTexture {
    _texture: wgpu::Texture,
    bind_group: wgpu::BindGroup,
    width: u32,
    height: u32,
    last_generation: u64,
}

struct GroupDrawGpu {
    index_start: u32,
    index_count: u32,
    video_id: Option<u64>,
    uniform_buffer: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
}

pub struct SceneRenderer {
    pipeline: wgpu::RenderPipeline,
    pipeline_inside: wgpu::RenderPipeline,
    bg_pipeline: wgpu::RenderPipeline,
    bg_uniform_buffer: wgpu::Buffer,
    bg_uniform_bind_group: wgpu::BindGroup,
    bg_texture: Option<GpuVideoTexture>,
    inside_view: bool,
    scene_buffer: wgpu::Buffer,
    scene_bind_group: wgpu::BindGroup,
    group_bgl: wgpu::BindGroupLayout,
    tex_bgl: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    fallback_bind_group: wgpu::BindGroup,
    vertex_buffer: Option<wgpu::Buffer>,
    index_buffer: Option<wgpu::Buffer>,
    mesh_version: u64,
    textures: HashMap<u64, GpuVideoTexture>,
    groups: Vec<GroupDrawGpu>,
    depth_view: Option<wgpu::TextureView>,
    depth_size: [u32; 2],
}

impl SceneRenderer {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, target_format: wgpu::TextureFormat) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("3d_mix_shader"),
            source: wgpu::ShaderSource::Wgsl(SHADER_WGSL.into()),
        });

        let scene_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("scene_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let group_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("group_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let tex_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tex_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("3d_mix_pipeline_layout"),
            bind_group_layouts: &[Some(&scene_bgl), Some(&group_bgl), Some(&tex_bgl)],
            immediate_size: 0,
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("3d_mix_pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<Vertex>() as wgpu::BufferAddress,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &[
                        wgpu::VertexAttribute {
                            offset: 0,
                            shader_location: 0,
                            format: wgpu::VertexFormat::Float32x3,
                        },
                        wgpu::VertexAttribute {
                            offset: 12,
                            shader_location: 1,
                            format: wgpu::VertexFormat::Float32x3,
                        },
                        wgpu::VertexAttribute {
                            offset: 24,
                            shader_location: 2,
                            format: wgpu::VertexFormat::Float32x2,
                        },
                    ],
                })],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: Some(wgpu::Face::Back),
                front_face: wgpu::FrontFace::Ccw,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let pipeline_inside = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("3d_mix_pipeline_inside"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<Vertex>() as wgpu::BufferAddress,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &[
                        wgpu::VertexAttribute {
                            offset: 0,
                            shader_location: 0,
                            format: wgpu::VertexFormat::Float32x3,
                        },
                        wgpu::VertexAttribute {
                            offset: 12,
                            shader_location: 1,
                            format: wgpu::VertexFormat::Float32x3,
                        },
                        wgpu::VertexAttribute {
                            offset: 24,
                            shader_location: 2,
                            format: wgpu::VertexFormat::Float32x2,
                        },
                    ],
                })],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: Some(wgpu::Face::Front),
                front_face: wgpu::FrontFace::Ccw,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let scene_uniform =
            build_scene_uniform(0.0, 0.0, 4.2, 1.0, &LightingSettings::default(), false);
        let scene_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("scene_uniform"),
            contents: bytemuck::bytes_of(&scene_uniform),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let scene_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("scene_bg"),
            layout: &scene_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: scene_buffer.as_entire_binding(),
            }],
        });

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("video_sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            ..Default::default()
        });

        let fallback_bind_group = create_checker_texture(device, queue, &tex_bgl, &sampler);

        let bg_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("3d_mix_bg_shader"),
            source: wgpu::ShaderSource::Wgsl(BG_SHADER_WGSL.into()),
        });
        let bg_uniform_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bg_uniform_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let bg_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("3d_mix_bg_pipeline_layout"),
            bind_group_layouts: &[Some(&bg_uniform_bgl), Some(&tex_bgl)],
            immediate_size: 0,
        });
        let bg_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("3d_mix_bg_pipeline"),
            layout: Some(&bg_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &bg_shader,
                entry_point: Some("vs_bg"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &bg_shader,
                entry_point: Some("fs_bg"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        let bg_uniform = BgUniform {
            tex_aspect: 1.0,
            viewport_aspect: 1.0,
            brightness: 1.0,
            offset_u: 0.0,
            offset_v: 0.0,
            zoom: 1.0,
            _pad: [0.0; 2],
        };
        let bg_uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("bg_uniform"),
            contents: bytemuck::bytes_of(&bg_uniform),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let bg_uniform_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_uniform_bg"),
            layout: &bg_uniform_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: bg_uniform_buffer.as_entire_binding(),
            }],
        });

        Self {
            pipeline,
            pipeline_inside,
            bg_pipeline,
            bg_uniform_buffer,
            bg_uniform_bind_group,
            bg_texture: None,
            inside_view: false,
            scene_buffer,
            scene_bind_group,
            group_bgl,
            tex_bgl,
            sampler,
            fallback_bind_group,
            vertex_buffer: None,
            index_buffer: None,
            mesh_version: 0,
            textures: HashMap::new(),
            groups: Vec::new(),
            depth_view: None,
            depth_size: [0, 0],
        }
    }

    pub fn ensure_depth(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        let w = width.max(1);
        let h = height.max(1);
        if self.depth_size == [w, h] && self.depth_view.is_some() {
            return;
        }
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("3d_mix_depth"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        self.depth_view = Some(texture.create_view(&wgpu::TextureViewDescriptor::default()));
        self.depth_size = [w, h];
    }

    pub fn upload_video_frame(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, upd: &FrameUpdate) {
        let frame = &upd.frame;
        let recreate = self
            .textures
            .get(&upd.video_id)
            .map(|t| t.width != frame.width || t.height != frame.height)
            .unwrap_or(true);

        if recreate {
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("video_tex"),
                size: wgpu::Extent3d {
                    width: frame.width,
                    height: frame.height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8UnormSrgb,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("video_bg"),
                layout: &self.tex_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&self.sampler),
                    },
                ],
            });
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                &frame.rgba,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(frame.width * 4),
                    rows_per_image: Some(frame.height),
                },
                wgpu::Extent3d {
                    width: frame.width,
                    height: frame.height,
                    depth_or_array_layers: 1,
                },
            );
            self.textures.insert(
                upd.video_id,
                GpuVideoTexture {
                    _texture: texture,
                    bind_group,
                    width: frame.width,
                    height: frame.height,
                    last_generation: frame.generation,
                },
            );
        } else if let Some(entry) = self.textures.get_mut(&upd.video_id) {
            if frame.generation > entry.last_generation {
                queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: &entry._texture,
                        mip_level: 0,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    &frame.rgba,
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(frame.width * 4),
                        rows_per_image: Some(frame.height),
                    },
                    wgpu::Extent3d {
                        width: frame.width,
                        height: frame.height,
                        depth_or_array_layers: 1,
                    },
                );
                entry.last_generation = frame.generation;
            }
        }
    }

    pub fn last_generation(&self, video_id: u64) -> u64 {
        self.textures
            .get(&video_id)
            .map(|t| t.last_generation)
            .unwrap_or(0)
    }

    pub fn last_bg_generation(&self) -> u64 {
        self.bg_texture
            .as_ref()
            .map(|t| t.last_generation)
            .unwrap_or(0)
    }

    pub fn upload_bg_frame(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        frame: &DecodedFrame,
    ) {
        let recreate = self
            .bg_texture
            .as_ref()
            .map(|t| t.width != frame.width || t.height != frame.height)
            .unwrap_or(true);

        if recreate {
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("bg_tex"),
                size: wgpu::Extent3d {
                    width: frame.width,
                    height: frame.height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8UnormSrgb,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg_tex_bg"),
                layout: &self.tex_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&self.sampler),
                    },
                ],
            });
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                &frame.rgba,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(frame.width * 4),
                    rows_per_image: Some(frame.height),
                },
                wgpu::Extent3d {
                    width: frame.width,
                    height: frame.height,
                    depth_or_array_layers: 1,
                },
            );
            self.bg_texture = Some(GpuVideoTexture {
                _texture: texture,
                bind_group,
                width: frame.width,
                height: frame.height,
                last_generation: frame.generation,
            });
        } else if let Some(entry) = self.bg_texture.as_mut() {
            if frame.generation != entry.last_generation {
                queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: &entry._texture,
                        mip_level: 0,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    &frame.rgba,
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(frame.width * 4),
                        rows_per_image: Some(frame.height),
                    },
                    wgpu::Extent3d {
                        width: frame.width,
                        height: frame.height,
                        depth_or_array_layers: 1,
                    },
                );
                entry.last_generation = frame.generation;
            }
        }
    }

    pub fn clear_bg(&mut self) {
        self.bg_texture = None;
    }

    pub fn set_bg_uniform(
        &self,
        queue: &wgpu::Queue,
        tex_aspect: f32,
        viewport_aspect: f32,
        brightness: f32,
        offset_u: f32,
        offset_v: f32,
        zoom: f32,
    ) {
        let bg_uniform = BgUniform {
            tex_aspect,
            viewport_aspect,
            brightness,
            offset_u,
            offset_v,
            zoom,
            _pad: [0.0; 2],
        };
        queue.write_buffer(&self.bg_uniform_buffer, 0, bytemuck::bytes_of(&bg_uniform));
    }

    pub fn retain_videos(&mut self, active_ids: &[u64]) {
        self.textures.retain(|id, _| active_ids.contains(id));
    }

    #[allow(clippy::too_many_arguments)]
    pub fn prepare_frame(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        viewport_px: [u32; 2],
        yaw: f32,
        pitch: f32,
        camera_distance: f32,
        lighting: &LightingSettings,
        inside_view: bool,
        fit_mode: FitMode,
        mesh: Option<&MeshData>,
        mesh_version: u64,
        group_specs: &[DrawGroupSpec],
        frame_updates: &[FrameUpdate],
        active_video_ids: &[u64],
    ) {
        self.ensure_depth(device, viewport_px[0], viewport_px[1]);
        self.retain_videos(active_video_ids);
        self.inside_view = inside_view;

        if self.mesh_version != mesh_version {
            if let Some(mesh) = mesh {
                self.vertex_buffer = Some(device.create_buffer_init(
                    &wgpu::util::BufferInitDescriptor {
                        label: Some("mesh_vb"),
                        contents: bytemuck::cast_slice(&mesh.vertices),
                        usage: wgpu::BufferUsages::VERTEX,
                    },
                ));
                self.index_buffer = Some(device.create_buffer_init(
                    &wgpu::util::BufferInitDescriptor {
                        label: Some("mesh_ib"),
                        contents: bytemuck::cast_slice(&mesh.indices),
                        usage: wgpu::BufferUsages::INDEX,
                    },
                ));
                self.mesh_version = mesh_version;
            }
        }

        for upd in frame_updates {
            self.upload_video_frame(device, queue, upd);
        }

        let aspect = if viewport_px[1] == 0 {
            1.0
        } else {
            viewport_px[0] as f32 / viewport_px[1] as f32
        };
        let scene_uniform =
            build_scene_uniform(yaw, pitch, camera_distance, aspect, lighting, inside_view);
        queue.write_buffer(&self.scene_buffer, 0, bytemuck::bytes_of(&scene_uniform));

        while self.groups.len() < group_specs.len() {
            let init = GroupUniform {
                video_aspect: 1.0,
                surface_aspect: 1.0,
                fit_mode: fit_mode.as_u32(),
                _pad: 0,
            };
            let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("group_uniform"),
                contents: bytemuck::bytes_of(&init),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("group_bg"),
                layout: &self.group_bgl,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: buffer.as_entire_binding(),
                }],
            });
            self.groups.push(GroupDrawGpu {
                index_start: 0,
                index_count: 0,
                video_id: None,
                uniform_buffer: buffer,
                bind_group: bg,
            });
        }
        self.groups.truncate(group_specs.len());

        for (gpu, spec) in self.groups.iter_mut().zip(group_specs.iter()) {
            gpu.index_start = spec.index_start;
            gpu.index_count = spec.index_count;
            gpu.video_id = spec.video_id;
            let u = GroupUniform {
                video_aspect: spec.video_aspect,
                surface_aspect: spec.surface_aspect,
                fit_mode: fit_mode.as_u32(),
                _pad: 0,
            };
            queue.write_buffer(&gpu.uniform_buffer, 0, bytemuck::bytes_of(&u));
        }
    }

    pub fn draw<'a>(&'a self, render_pass: &mut wgpu::RenderPass<'a>) {
        if let Some(bg_tex) = &self.bg_texture {
            render_pass.set_pipeline(&self.bg_pipeline);
            render_pass.set_bind_group(0, &self.bg_uniform_bind_group, &[]);
            render_pass.set_bind_group(1, &bg_tex.bind_group, &[]);
            render_pass.draw(0..3, 0..1);
        }

        let (Some(vb), Some(ib)) = (&self.vertex_buffer, &self.index_buffer) else {
            return;
        };

        let pipeline = if self.inside_view {
            &self.pipeline_inside
        } else {
            &self.pipeline
        };
        render_pass.set_pipeline(pipeline);
        render_pass.set_bind_group(0, &self.scene_bind_group, &[]);
        render_pass.set_vertex_buffer(0, vb.slice(..));
        render_pass.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);

        for grp in &self.groups {
            let tex_bg = grp
                .video_id
                .and_then(|id| self.textures.get(&id))
                .map(|t| &t.bind_group)
                .unwrap_or(&self.fallback_bind_group);
            render_pass.set_bind_group(1, &grp.bind_group, &[]);
            render_pass.set_bind_group(2, tex_bg, &[]);
            render_pass.draw_indexed(grp.index_start..(grp.index_start + grp.index_count), 0, 0..1);
        }
    }

    pub fn depth_view(&self) -> Option<&wgpu::TextureView> {
        self.depth_view.as_ref()
    }
}

fn create_checker_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    layout: &wgpu::BindGroupLayout,
    sampler: &wgpu::Sampler,
) -> wgpu::BindGroup {
    let size = 128u32;
    let mut data = Vec::with_capacity((size * size * 4) as usize);
    for y in 0..size {
        for x in 0..size {
            let cell = ((x / 16) + (y / 16)) % 2;
            let border = x % 16 == 0 || y % 16 == 0;
            let (r, g, b) = if border {
                (68, 78, 98)
            } else if cell == 0 {
                (42, 48, 62)
            } else {
                (54, 62, 78)
            };
            data.extend_from_slice(&[r, g, b, 255]);
        }
    }

    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("fallback_checker"),
        size: wgpu::Extent3d {
            width: size,
            height: size,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &data,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(size * 4),
            rows_per_image: Some(size),
        },
        wgpu::Extent3d {
            width: size,
            height: size,
            depth_or_array_layers: 1,
        },
    );
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("fallback_bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
        ],
    })
}

pub struct SceneCallback {
    pub yaw: f32,
    pub pitch: f32,
    pub camera_distance: f32,
    pub lighting: LightingSettings,
    pub inside_view: bool,
    pub fit_mode: FitMode,
    pub mesh: Option<Arc<MeshData>>,
    pub mesh_version: u64,
    pub group_specs: Vec<DrawGroupSpec>,
    pub frame_updates: Vec<FrameUpdate>,
    pub active_video_ids: Vec<u64>,
    pub viewport_px: [u32; 2],
    pub bg_enabled: bool,
    pub bg_tex_aspect: f32,
    pub bg_brightness: f32,
    pub bg_offset_u: f32,
    pub bg_offset_v: f32,
    pub bg_zoom: f32,
    pub bg_frame_update: Option<DecodedFrame>,
}

impl egui_wgpu::CallbackTrait for SceneCallback {
    fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        _screen_descriptor: &egui_wgpu::ScreenDescriptor,
        _egui_encoder: &mut wgpu::CommandEncoder,
        resources: &mut egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        let Some(renderer) = resources.get_mut::<SceneRenderer>() else {
            return Vec::new();
        };

        if !self.bg_enabled {
            renderer.clear_bg();
        } else {
            if let Some(bg_frame) = &self.bg_frame_update {
                renderer.upload_bg_frame(device, queue, bg_frame);
            }
            let viewport_aspect = if self.viewport_px[1] == 0 {
                1.0
            } else {
                self.viewport_px[0] as f32 / self.viewport_px[1] as f32
            };
            let bg_uniform = BgUniform {
                tex_aspect: self.bg_tex_aspect,
                viewport_aspect,
                brightness: self.bg_brightness,
                offset_u: self.bg_offset_u,
                offset_v: self.bg_offset_v,
                zoom: self.bg_zoom,
                _pad: [0.0; 2],
            };
            queue.write_buffer(
                &renderer.bg_uniform_buffer,
                0,
                bytemuck::bytes_of(&bg_uniform),
            );
        }

        renderer.prepare_frame(
            device,
            queue,
            self.viewport_px,
            self.yaw,
            self.pitch,
            self.camera_distance,
            &self.lighting,
            self.inside_view,
            self.fit_mode,
            self.mesh.as_deref(),
            self.mesh_version,
            &self.group_specs,
            &self.frame_updates,
            &self.active_video_ids,
        );

        Vec::new()
    }

    fn paint(
        &self,
        _info: egui::PaintCallbackInfo,
        render_pass: &mut wgpu::RenderPass<'static>,
        resources: &egui_wgpu::CallbackResources,
    ) {
        let Some(renderer) = resources.get::<SceneRenderer>() else {
            return;
        };

        if let Some(bg_tex) = &renderer.bg_texture {
            render_pass.set_pipeline(&renderer.bg_pipeline);
            render_pass.set_bind_group(0, &renderer.bg_uniform_bind_group, &[]);
            render_pass.set_bind_group(1, &bg_tex.bind_group, &[]);
            render_pass.draw(0..3, 0..1);
        }

        let (Some(vb), Some(ib)) = (&renderer.vertex_buffer, &renderer.index_buffer) else {
            return;
        };

        let pipeline = if renderer.inside_view {
            &renderer.pipeline_inside
        } else {
            &renderer.pipeline
        };
        render_pass.set_pipeline(pipeline);
        render_pass.set_bind_group(0, &renderer.scene_bind_group, &[]);
        render_pass.set_vertex_buffer(0, vb.slice(..));
        render_pass.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);

        for grp in &renderer.groups {
            let tex_bg = grp
                .video_id
                .and_then(|id| renderer.textures.get(&id))
                .map(|t| &t.bind_group)
                .unwrap_or(&renderer.fallback_bind_group);
            render_pass.set_bind_group(1, &grp.bind_group, &[]);
            render_pass.set_bind_group(2, tex_bg, &[]);
            render_pass.draw_indexed(grp.index_start..(grp.index_start + grp.index_count), 0, 0..1);
        }
    }
}
