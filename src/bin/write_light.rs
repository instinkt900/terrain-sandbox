//! Write the built-in light profile to assets/light/default.ron, as a start for your own.
//!
//! cargo run --bin write_light

use terrain_sandbox::sky::light::LightProfile;

fn main() -> anyhow::Result<()> {
    let path = LightProfile::default_path();
    std::fs::create_dir_all(path.parent().unwrap())?;
    let text = ron::ser::to_string_pretty(&LightProfile::built_in(), Default::default())?;
    std::fs::write(&path, text)?;
    println!("wrote {}", path.display());
    Ok(())
}
