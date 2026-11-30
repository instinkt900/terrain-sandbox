//! Load and save tiles on a background thread, so the frame never waits for the disk.

use std::collections::{HashSet, VecDeque};
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread::JoinHandle;

use glam::Vec3;

use super::tiles::TileMap;
use super::{TileCoord, World};
use crate::terrain::heightmap::Heightmap;
use crate::terrain::tile::TerrainTile;

/// What `Streamer::update` did this frame, for the renderer.
#[derive(Default)]
pub struct StreamEvents {
    pub loaded: Vec<TileCoord>,
    pub unloaded: Vec<TileCoord>,
    /// Unloaded tiles that had edits, with their heights (for the horizon mesh).
    pub unloaded_edits: Vec<(TileCoord, Heightmap)>,
}

/// Work for the loader thread.
enum Request {
    Load(TileCoord),
    Save(TileCoord, Box<TerrainTile>),
}

pub struct Streamer {
    requests: Option<Sender<Request>>,
    loaded: Receiver<(TileCoord, anyhow::Result<TerrainTile>)>,
    thread: Option<JoinHandle<()>>,
    /// Asked for, not arrived yet.
    pending: HashSet<TileCoord>,
    /// Arrived, waiting for their turn to be uploaded (see `take_ready`).
    ready: VecDeque<(TileCoord, TerrainTile)>,
}

impl Streamer {
    pub fn new(world: World) -> Self {
        let (request_tx, request_rx) = mpsc::channel::<Request>();
        let (loaded_tx, loaded) = mpsc::channel();
        // The thread owns the world and the receiving end of the requests. It ends when the
        // `Sender` is dropped: `recv` then returns an error and the loop stops.
        let thread = std::thread::Builder::new()
            .name("tile loader".into())
            .spawn(move || {
                while let Ok(request) = request_rx.recv() {
                    match request {
                        Request::Load(coord) => {
                            let result = world.load_tile(coord);
                            if loaded_tx.send((coord, result)).is_err() {
                                break; // the main thread has gone
                            }
                        }
                        Request::Save(coord, tile) => {
                            if let Err(e) = world.save_tile(coord, &tile) {
                                log::error!("saving tile {coord:?} failed: {e:#}");
                            }
                        }
                    }
                }
            })
            .expect("start the loader thread");
        Self {
            requests: Some(request_tx),
            loaded,
            thread: Some(thread),
            pending: HashSet::new(),
            ready: VecDeque::new(),
        }
    }

    fn send(&self, request: Request) {
        if let Some(requests) = &self.requests {
            // Fails only if the thread panicked; there is nothing better to do than log it.
            if requests.send(request).is_err() {
                log::error!("the tile loader thread has stopped");
            }
        }
    }

    /// Ask for every tile in `wanted` that is not loaded or on its way.
    pub fn request(&mut self, wanted: &[TileCoord], is_loaded: impl Fn(TileCoord) -> bool) {
        for &coord in wanted {
            let waiting = self.ready.iter().any(|(c, _)| *c == coord);
            if !is_loaded(coord) && !waiting && self.pending.insert(coord) {
                self.send(Request::Load(coord));
            }
        }
    }

    /// Save a tile in the background. The tile moves to the loader thread.
    pub fn save(&self, coord: TileCoord, tile: TerrainTile) {
        self.send(Request::Save(coord, Box::new(tile)));
    }

    /// Collect finished loads, and hand out at most `budget` of them. The rest wait for later
    /// frames: uploading a tile to the GPU takes time, and a burst of tiles would make a stutter.
    pub fn take_ready(&mut self, budget: usize) -> Vec<(TileCoord, TerrainTile)> {
        for (coord, result) in self.loaded.try_iter() {
            self.pending.remove(&coord);
            match result {
                Ok(tile) => self.ready.push_back((coord, tile)),
                Err(e) => log::error!("loading tile {coord:?} failed: {e:#}"),
            }
        }
        let n = budget.min(self.ready.len());
        self.ready.drain(..n).collect()
    }

    /// Forget ready tiles that are no longer wanted (the camera moved on before they were uploaded).
    pub fn drop_unwanted(&mut self, wanted: &HashSet<TileCoord>) {
        self.ready.retain(|(coord, _)| wanted.contains(coord));
    }

    /// One frame of streaming around `position`: ask for missing tiles, add at most
    /// `budget` arrived tiles to `tiles`, and unload tiles that are far away (saving them in the
    /// background if they have changes).
    pub fn update(
        &mut self,
        position: Vec3,
        radius: i32,
        budget: usize,
        tiles: &mut TileMap,
    ) -> StreamEvents {
        let mut events = StreamEvents::default();
        let wanted = wanted_tiles(position, radius);
        self.request(&wanted, |c| tiles.contains(c));

        for (coord, tile) in self.take_ready(budget) {
            tiles.insert(coord, tile);
            // Loaded neighbours win: they may have edits on the shared edge.
            tiles.stitch(coord, 0.0);
            events.loaded.push(coord);
        }

        // Unload tiles that are more than one tile outside the load square. The extra tile of
        // room stops tiles from loading and unloading again and again at the border.
        let keep: HashSet<TileCoord> = wanted_tiles(position, radius + 1).into_iter().collect();
        self.drop_unwanted(&keep);
        let far: Vec<TileCoord> = tiles
            .tiles
            .keys()
            .filter(|c| !keep.contains(c))
            .copied()
            .collect();
        for coord in far {
            let loaded = tiles.tiles.remove(&coord).expect("listed above");
            if loaded.unsaved {
                events
                    .unloaded_edits
                    .push((coord, loaded.tile.heights.clone()));
                self.save(coord, loaded.tile);
            }
            events.unloaded.push(coord);
        }
        events
    }

    pub fn pending_count(&self) -> usize {
        self.pending.len() + self.ready.len()
    }
}

impl Drop for Streamer {
    /// Finish the queued saves before the program ends.
    fn drop(&mut self) {
        self.requests.take(); // drop the sender: the thread's loop ends after the last request
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// The tiles within `radius` tiles of a position, nearest first.
pub fn wanted_tiles(position: Vec3, radius: i32) -> Vec<TileCoord> {
    let center = TileCoord::at(position.x, position.z);
    let mut tiles = Vec::new();
    for dz in -radius..=radius {
        for dx in -radius..=radius {
            tiles.push(center.offset(dx, dz));
        }
    }
    // Nearest first: the tile under the camera loads before the ones at the edge.
    let distance = |c: &TileCoord| {
        let (ox, oz) = c.origin();
        let half = super::consts::TILE_SIZE * 0.5;
        (ox + half - position.x).powi(2) + (oz + half - position.z).powi(2)
    };
    tiles.sort_by(|a, b| distance(a).total_cmp(&distance(b)));
    tiles
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    #[test]
    fn wanted_tiles_are_a_square_nearest_first() {
        let tiles = wanted_tiles(Vec3::new(300.0, 0.0, 100.0), 1);
        assert_eq!(tiles.len(), 9);
        assert_eq!(
            tiles[0],
            TileCoord { x: 1, z: 0 },
            "the tile under the camera comes first"
        );
        assert!(tiles.contains(&TileCoord { x: 0, z: -1 }));
        assert!(tiles.contains(&TileCoord { x: 2, z: 1 }));
    }

    /// Call `update` until `done` says so, or give up after 30 seconds.
    fn run_until(
        streamer: &mut Streamer,
        position: Vec3,
        tiles: &mut TileMap,
        events: &mut StreamEvents,
        done: impl Fn(&TileMap) -> bool,
    ) {
        let start = Instant::now();
        while !done(tiles) {
            assert!(
                start.elapsed() < Duration::from_secs(30),
                "streaming took too long"
            );
            let e = streamer.update(position, 1, 2, tiles);
            events.loaded.extend(e.loaded);
            events.unloaded.extend(e.unloaded);
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    #[test]
    fn moving_loads_new_tiles_unloads_old_ones_and_saves_edits() {
        let dir = std::env::temp_dir().join(format!("terrain-sandbox-move-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let world = World::open_or_create(&dir).unwrap();
        let mut streamer = Streamer::new(world.clone());
        let mut tiles = TileMap::default();
        let mut events = StreamEvents::default();

        // Start at tile (0, 0): radius 1 loads 3 × 3 tiles.
        let home = Vec3::new(128.0, 0.0, 128.0);
        run_until(&mut streamer, home, &mut tiles, &mut events, |t| {
            t.tiles.len() == 9
        });
        assert_eq!(events.loaded.len(), 9);

        // Edit the home tile, then fly 10 tiles east.
        let origin = TileCoord { x: 0, z: 0 };
        let loaded = tiles.tiles.get_mut(&origin).unwrap();
        loaded.tile.heights.set(5, 5, 99.0);
        loaded.unsaved = true;
        let away = Vec3::new(128.0 + 2560.0, 0.0, 128.0);
        run_until(&mut streamer, away, &mut tiles, &mut events, |t| {
            t.tiles.len() == 9 && t.contains(TileCoord { x: 10, z: 0 })
        });
        assert!(events.unloaded.contains(&origin));
        assert!(!tiles.contains(origin));

        // The edit was saved on the loader thread. Dropping the streamer waits for it.
        drop(streamer);
        assert_eq!(world.load_tile(origin).unwrap().heights.get(5, 5), 99.0);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn loads_arrive_from_the_thread_and_respect_the_budget() {
        let dir =
            std::env::temp_dir().join(format!("terrain-sandbox-stream-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let world = World::open_or_create(&dir).unwrap();
        let mut streamer = Streamer::new(world);

        let wanted = [TileCoord { x: 0, z: 0 }, TileCoord { x: 1, z: 0 }];
        streamer.request(&wanted, |_| false);
        streamer.request(&wanted, |_| false); // asking twice must not load twice
        assert_eq!(streamer.pending_count(), 2);

        let mut got = Vec::new();
        let start = Instant::now();
        while got.len() < 2 && start.elapsed() < Duration::from_secs(30) {
            let batch = streamer.take_ready(1);
            assert!(batch.len() <= 1, "budget of one tile per call");
            got.extend(batch.into_iter().map(|(c, _)| c));
            std::thread::sleep(Duration::from_millis(5));
        }
        got.sort_by_key(|c| c.x);
        assert_eq!(got, wanted);
        assert_eq!(streamer.pending_count(), 0);
        drop(streamer);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
