//! Write the built-in light profiles to assets/light/, and the example zones to
//! assets/zones.ron, as a start for your own.
//!
//! cargo run --bin write_light

use terrain_sandbox::sky::light::LightProfile;
use terrain_sandbox::zones::{ZoneSet, example_zones};

fn main() -> anyhow::Result<()> {
    let dir = LightProfile::default_path().parent().unwrap().to_path_buf();
    std::fs::create_dir_all(&dir)?;
    for (file, profile) in [
        ("default.ron", LightProfile::built_in()),
        ("mist.ron", LightProfile::mist()),
        ("frost.ron", LightProfile::frost()),
    ] {
        let path = dir.join(file);
        std::fs::write(
            &path,
            ron::ser::to_string_pretty(&profile, Default::default())?,
        )?;
        println!("wrote {}", path.display());
    }
    let path = ZoneSet::default_path();
    std::fs::write(
        &path,
        ron::ser::to_string_pretty(&example_zones(), Default::default())?,
    )?;
    println!("wrote {}", path.display());
    Ok(())
}
