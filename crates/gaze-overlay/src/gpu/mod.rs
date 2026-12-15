//! GPU rendering with wgpu 31 on DX12.

pub mod block_on;
pub mod pod;
pub mod renderer;
pub mod scene;
pub mod text;

#[cfg(test)]
mod shader_tests;

#[cfg(test)]
mod gpu_tests;
