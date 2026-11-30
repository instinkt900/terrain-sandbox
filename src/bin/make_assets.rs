//! Write the built-in models to assets/models/*.glb.
//!
//! cargo run --bin make_assets

use terrain_sandbox::objects::{glb, library, shapes};

fn main() -> anyhow::Result<()> {
    let dir = library::models_dir();
    std::fs::create_dir_all(&dir)?;
    for (name, mesh) in shapes::all_models() {
        let path = dir.join(format!("{name}.glb"));
        std::fs::write(&path, glb::write_glb(&mesh))?;
        println!("{}: {} triangles", path.display(), mesh.triangle_count());
    }
    Ok(())
}
