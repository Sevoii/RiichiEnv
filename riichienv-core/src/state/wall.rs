use rand::prelude::*;
use rand::rngs::StdRng;
use rand_chacha::ChaCha20Rng;
use rand_core::{Rng, SeedableRng};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::types::TILES_4P;

/// Wall state for 4-player mahjong (136 tiles).
#[derive(Debug, Clone)]
pub struct WallState {
    pub tiles: Vec<u8>,
    pub dora_indicators: Vec<u8>,
    pub rinshan_draw_count: u8,
    pub pending_kan_dora_count: u8,
    pub drawable_count: u8,
    pub wall_digest: String,
    pub salt: String,
    pub seed: Option<u64>,
    pub hand_index: u64,
    /// The 136-tile permutation this round was dealt from, as a [`WallLayout`].
    /// `None` when the wall was not loaded as a full permutation (event mode).
    pub layout: Option<WallLayout>,
}

impl WallState {
    pub fn new(seed: Option<u64>) -> Self {
        Self {
            tiles: Vec::new(),
            dora_indicators: Vec::new(),
            rinshan_draw_count: 0,
            pending_kan_dora_count: 0,
            drawable_count: 0,
            wall_digest: String::new(),
            salt: String::new(),
            seed,
            hand_index: 0,
            layout: None,
        }
    }

    /// Re-seed the legacy shuffle: the hand counter starts over as well.
    pub fn set_seed(&mut self, seed: Option<u64>) {
        self.seed = seed;
        self.hand_index = 0;
    }

    pub fn shuffle(&mut self) {
        let mut w: Vec<u8> = (0..TILES_4P as u8).collect();
        let mut rng = if let Some(episode_seed) = self.seed {
            let hand_seed = splitmix64(episode_seed.wrapping_add(self.hand_index));
            self.hand_index = self.hand_index.wrapping_add(1);
            StdRng::seed_from_u64(hand_seed)
        } else {
            self.hand_index = self.hand_index.wrapping_add(1);
            StdRng::from_rng(&mut rand::rng())
        };

        w.shuffle(&mut rng);
        self.salt = format!("{:016x}", rng.next_u64());

        let mut hasher = Sha256::new();
        hasher.update(self.salt.as_bytes());
        for &t in &w {
            hasher.update([t]);
        }
        self.wall_digest = format!("{:x}", hasher.finalize());

        w.reverse();
        self.tiles = w;
        self.record_layout();

        self.dora_indicators.clear();
        if self.tiles.len() > 5 {
            self.dora_indicators.push(self.tiles[4]);
        }
        self.rinshan_draw_count = 0;
        self.pending_kan_dora_count = 0;
        self.drawable_count = 0;
    }

    /// Load the deterministic wall of a round (see [`round_wall`]). `salt` is the game
    /// seed and `wall_digest` the SHA-256 of salt and permutation, as the legacy shuffle sets them.
    pub fn load_round_wall(&mut self, game_seed: u64, round_wind: u8, kyoku: u8, honba: u8) {
        let w = round_wall(game_seed, round_wind, kyoku, honba);
        self.salt = format!("{:016x}", game_seed);
        let mut hasher = Sha256::new();
        hasher.update(self.salt.as_bytes());
        hasher.update(&w);
        self.wall_digest = format!("{:x}", hasher.finalize());
        self.load_wall(w);
    }

    pub fn load_wall(&mut self, tiles: Vec<u8>) {
        let mut t = tiles;
        t.reverse();
        self.tiles = t;
        self.record_layout();
        self.dora_indicators.clear();
        if self.tiles.len() > 5 {
            self.dora_indicators.push(self.tiles[4]);
        }
        self.rinshan_draw_count = 0;
        self.pending_kan_dora_count = 0;
        self.drawable_count = 0;
    }
}

impl WallState {
    /// Remember the freshly loaded wall as a layout, if it is a full permutation.
    fn record_layout(&mut self) {
        let perm: Vec<u8> = self.tiles.iter().rev().copied().collect();
        self.layout = WallLayout::from_permutation(&perm).ok();
    }
}

fn splitmix64(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9E3779B97F4A7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^ (z >> 31)
}

// ---------------------------------------------------------------------------
// Deterministic round walls and the wall layout
// ---------------------------------------------------------------------------

/// How a seeded game derives the wall of each round.
#[cfg_attr(
    feature = "python",
    pyo3::pyclass(module = "riichienv._riichienv", eq, eq_int, from_py_object)
)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum SeedMode {
    /// Opt-in. The wall of a round is a pure function of `(seed, round_wind, kyoku, honba)`,
    /// see [`round_wall`].
    PerRound = 1,
    /// The wall of the n-th hand dealt since the seed was set is `splitmix64(seed + n)`.
    /// The upstream behaviour, and the default.
    #[default]
    Legacy = 0,
}

/// Number of tiles in a 4-player wall.
pub const WALL_SIZE: usize = 136;
/// Tiles that can be drawn from the live wall: 136 - 52 (haipai) - 4 (rinshan) - 10 (dora, ura).
pub const LIVE_WALL_SIZE: usize = 70;

const WALL_SEED_DOMAIN: &[u8] = b"riichienv-wall-v1";

/// Uniform value in `0..n` from `rng` by rejection sampling. Spelled out here, rather
/// than taken from `rand`, so that the walls do not depend on how `rand` shuffles.
fn bounded(rng: &mut ChaCha20Rng, n: u64) -> u64 {
    let zone = (u64::MAX / n) * n;
    loop {
        let x = rng.next_u64();
        if x < zone {
            return x % n;
        }
    }
}

/// The wall of one round as a pure function of the game seed and the round identity.
///
/// It does not depend on the hands played before or on the players' actions, so two
/// games that reach the same round and honba see the same wall.
///
/// # RNG stream contract
///
/// The RNG is `rand_chacha::ChaCha20Rng` (`rand_chacha =0.10.0`, on `rand_core =0.10.0`,
/// both pinned in `Cargo.toml`), built with `SeedableRng::from_seed(key)` from the 32
/// digest bytes below. Its output is read only through `Rng::next_u64()`, which takes two
/// consecutive little-endian 32-bit words of the ChaCha20 keystream (64-bit block
/// counter, zero nonce, first word in the low half). Each swap index comes from
/// `bounded(rng, i + 1)`: draw `x = next_u64()`; if `x < zone` with
/// `zone = (u64::MAX / n) * n`, the result is `x % n`, otherwise `x` is discarded and
/// the next one is drawn. The golden vectors in the tests pin the whole contract.
///
/// # Seed
///
/// The RNG is `ChaCha20Rng` seeded with `SHA-256(b"riichienv-wall-v1" || game_seed
/// (u64 LE) || round_wind (u32 LE) || kyoku (u32 LE) || honba (u32 LE))`, and the
/// permutation `[0, 1, .., 135]` is shuffled by Fisher-Yates from the back
/// (`for i in (1..136).rev() { swap(i, uniform(0..=i)) }`). `kyoku` is 1-based (oya + 1).
/// The result is in `load_wall` format (see [`WallLayout`]).
pub fn round_wall(game_seed: u64, round_wind: u8, kyoku: u8, honba: u8) -> Vec<u8> {
    let mut hasher = Sha256::new();
    hasher.update(WALL_SEED_DOMAIN);
    hasher.update(game_seed.to_le_bytes());
    hasher.update((round_wind as u32).to_le_bytes());
    hasher.update((kyoku as u32).to_le_bytes());
    hasher.update((honba as u32).to_le_bytes());
    let key: [u8; 32] = hasher.finalize().into();
    let mut rng = ChaCha20Rng::from_seed(key);
    let mut w: Vec<u8> = (0..WALL_SIZE as u8).collect();
    for i in (1..WALL_SIZE).rev() {
        let j = bounded(&mut rng, i as u64 + 1) as usize;
        w.swap(i, j);
    }
    w
}

/// Why a [`WallLayout`] or a permutation is not valid.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WallLayoutError {
    /// A section has the wrong number of tiles.
    Length {
        what: &'static str,
        expected: usize,
        got: usize,
    },
    /// A tile id is outside `0..136`.
    OutOfRange(u8),
    /// A tile id appears more than once.
    Duplicate(u8),
}

impl std::fmt::Display for WallLayoutError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Length {
                what,
                expected,
                got,
            } => {
                write!(f, "{what} must have {expected} tiles, got {got}")
            }
            Self::OutOfRange(t) => write!(f, "tile {t} is outside 0..136"),
            Self::Duplicate(t) => write!(f, "tile {t} appears more than once"),
        }
    }
}

impl std::error::Error for WallLayoutError {}

/// The tiles of a round by role: where they were dealt and where they will be drawn.
///
/// A layout holds each of the 136 tiles exactly once. It is a bijective view of the
/// 136-permutation `w` that `load_wall` takes, where the engine deals and draws from
/// the front of `w`:
///
/// | positions in `w`        | role                                                          |
/// |-------------------------|---------------------------------------------------------------|
/// | `16r + 4j + k`, r<3     | haipai: round `r`, seat `j` from oya, k-th tile               |
/// | `48 + j`                | haipai: 13th tile of seat `j` from oya                        |
/// | `52 .. 122` (70 tiles)  | live wall in draw order, `52` = oya's first draw              |
/// | `135, 134, 133, 132`    | rinshan tiles in draw order                                   |
/// | `131, 129, 127, 125, 123` | dora indicators 1..5                                        |
/// | `130, 128, 126, 124, 122` | ura indicators 1..5 (ura `i` lies under dora indicator `i`) |
///
/// `haipai[j]` is the 13 tiles of the seat `(oya + j) % 4`. After `k` kans only the
/// first `70 - k` live tiles are drawn; the rest move to the end of the dead wall.
#[cfg_attr(
    feature = "python",
    pyo3::pyclass(module = "riichienv._riichienv", from_py_object, eq, frozen)
)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WallLayout {
    pub haipai: [[u8; 13]; 4],
    pub live: Vec<u8>,
    pub rinshan: [u8; 4],
    pub dora_ind: [u8; 5],
    pub ura_ind: [u8; 5],
}

impl WallLayout {
    /// Split a 136-permutation (`load_wall` format) into its sections.
    pub fn from_permutation(w: &[u8]) -> Result<Self, WallLayoutError> {
        check_permutation(w)?;
        let mut haipai = [[0u8; 13]; 4];
        for (j, hand) in haipai.iter_mut().enumerate() {
            for (n, slot) in hand.iter_mut().enumerate() {
                *slot = if n < 12 {
                    w[16 * (n / 4) + 4 * j + n % 4]
                } else {
                    w[48 + j]
                };
            }
        }
        Ok(Self {
            haipai,
            live: w[52..52 + LIVE_WALL_SIZE].to_vec(),
            rinshan: std::array::from_fn(|i| w[135 - i]),
            dora_ind: std::array::from_fn(|i| w[131 - 2 * i]),
            ura_ind: std::array::from_fn(|i| w[130 - 2 * i]),
        })
    }

    /// Check that the sections have the right sizes and hold each tile once.
    pub fn validate(&self) -> Result<(), WallLayoutError> {
        if self.live.len() != LIVE_WALL_SIZE {
            return Err(WallLayoutError::Length {
                what: "live",
                expected: LIVE_WALL_SIZE,
                got: self.live.len(),
            });
        }
        self.to_permutation().map(|_| ())
    }

    /// Join the sections into a 136-permutation (`load_wall` format).
    pub fn to_permutation(&self) -> Result<Vec<u8>, WallLayoutError> {
        if self.live.len() != LIVE_WALL_SIZE {
            return Err(WallLayoutError::Length {
                what: "live",
                expected: LIVE_WALL_SIZE,
                got: self.live.len(),
            });
        }
        let mut w = vec![0u8; WALL_SIZE];
        for (j, hand) in self.haipai.iter().enumerate() {
            for (n, &t) in hand.iter().enumerate() {
                let pos = if n < 12 {
                    16 * (n / 4) + 4 * j + n % 4
                } else {
                    48 + j
                };
                w[pos] = t;
            }
        }
        w[52..52 + LIVE_WALL_SIZE].copy_from_slice(&self.live);
        for i in 0..4 {
            w[135 - i] = self.rinshan[i];
        }
        for i in 0..5 {
            w[131 - 2 * i] = self.dora_ind[i];
            w[130 - 2 * i] = self.ura_ind[i];
        }
        check_permutation(&w)?;
        Ok(w)
    }
}

fn check_permutation(w: &[u8]) -> Result<(), WallLayoutError> {
    if w.len() != WALL_SIZE {
        return Err(WallLayoutError::Length {
            what: "wall",
            expected: WALL_SIZE,
            got: w.len(),
        });
    }
    let mut seen = [false; WALL_SIZE];
    for &t in w {
        let slot = seen
            .get_mut(t as usize)
            .ok_or(WallLayoutError::OutOfRange(t))?;
        if *slot {
            return Err(WallLayoutError::Duplicate(t));
        }
        *slot = true;
    }
    Ok(())
}

#[cfg(feature = "python")]
#[pyo3::pymethods]
impl WallLayout {
    /// `haipai` is 4 hands of 13 tiles (seat order from oya).
    #[new]
    fn py_new(
        haipai: Vec<Vec<u8>>,
        live: Vec<u8>,
        rinshan: Vec<u8>,
        dora_ind: Vec<u8>,
        ura_ind: Vec<u8>,
    ) -> pyo3::PyResult<Self> {
        let bad = |e: String| pyo3::exceptions::PyValueError::new_err(e);
        let hands: Vec<[u8; 13]> = haipai
            .into_iter()
            .map(|h| {
                <[u8; 13]>::try_from(h)
                    .map_err(|h| bad(format!("haipai hand needs 13 tiles, got {}", h.len())))
            })
            .collect::<Result<_, _>>()?;
        let layout = Self {
            haipai: <[[u8; 13]; 4]>::try_from(hands)
                .map_err(|h| bad(format!("haipai needs 4 hands, got {}", h.len())))?,
            live,
            rinshan: <[u8; 4]>::try_from(rinshan)
                .map_err(|v| bad(format!("rinshan needs 4 tiles, got {}", v.len())))?,
            dora_ind: <[u8; 5]>::try_from(dora_ind)
                .map_err(|v| bad(format!("dora_ind needs 5 tiles, got {}", v.len())))?,
            ura_ind: <[u8; 5]>::try_from(ura_ind)
                .map_err(|v| bad(format!("ura_ind needs 5 tiles, got {}", v.len())))?,
        };
        layout.validate().map_err(|e| bad(e.to_string()))?;
        Ok(layout)
    }

    /// Split a 136-permutation (`load_wall` format).
    #[staticmethod]
    #[pyo3(name = "from_permutation")]
    fn py_from_permutation(perm: Vec<u8>) -> pyo3::PyResult<Self> {
        Self::from_permutation(&perm)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))
    }

    /// Join into a 136-permutation (`load_wall` format).
    #[pyo3(name = "to_permutation")]
    fn py_to_permutation(&self) -> pyo3::PyResult<Vec<u32>> {
        self.to_permutation()
            .map(|w| w.into_iter().map(u32::from).collect())
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))
    }

    #[getter]
    fn haipai(&self) -> Vec<Vec<u32>> {
        self.haipai
            .iter()
            .map(|h| h.iter().map(|&t| t as u32).collect())
            .collect()
    }

    #[getter]
    fn live(&self) -> Vec<u32> {
        self.live.iter().map(|&t| t as u32).collect()
    }

    #[getter]
    fn rinshan(&self) -> Vec<u32> {
        self.rinshan.iter().map(|&t| t as u32).collect()
    }

    #[getter]
    fn dora_ind(&self) -> Vec<u32> {
        self.dora_ind.iter().map(|&t| t as u32).collect()
    }

    #[getter]
    fn ura_ind(&self) -> Vec<u32> {
        self.ura_ind.iter().map(|&t| t as u32).collect()
    }

    fn __repr__(&self) -> String {
        format!(
            "WallLayout(haipai={:?}, live=<{} tiles>, rinshan={:?}, dora_ind={:?}, ura_ind={:?})",
            self.haipai,
            self.live.len(),
            self.rinshan,
            self.dora_ind,
            self.ura_ind
        )
    }
}

/// Python access to [`round_wall`].
#[cfg(feature = "python")]
#[pyo3::pyfunction]
#[pyo3(name = "round_wall")]
pub fn round_wall_py(game_seed: u64, round_wind: u8, kyoku: u8, honba: u8) -> Vec<u32> {
    round_wall(game_seed, round_wind, kyoku, honba)
        .into_iter()
        .map(u32::from)
        .collect()
}
