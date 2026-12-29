//! Attack tables. Sliders use magic bitboards; the magics were found by random search.

use crate::types::*;
use std::sync::OnceLock;

const ROOK_DIRS: [(i8, i8); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];
const BISHOP_DIRS: [(i8, i8); 4] = [(1, 1), (1, -1), (-1, 1), (-1, -1)];
const KNIGHT_STEPS: [(i8, i8); 8] =
    [(1, 2), (2, 1), (-1, 2), (-2, 1), (1, -2), (2, -1), (-1, -2), (-2, -1)];
const KING_STEPS: [(i8, i8); 8] =
    [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)];

const RANK_1: Bitboard = 0xFF;
const FILE_A: Bitboard = 0x0101_0101_0101_0101;

const ROOK_MAGICS: [u64; 64] = [
    0x0980008011400020, 0x8340004410002000, 0x0880200090008268, 0x0080080080100004,
    0x8100110004020800, 0x0300010004000822, 0x08801A0029000080, 0x8100050001204882,
    0x0844800081400320, 0x0804402010004000, 0x0108802003100480, 0x0004808008001000,
    0x0003001801001014, 0x0002000200041008, 0x0004008108042210, 0x0105000100009042,
    0x0400808000400021, 0xC100404010002000, 0x0060008010002088, 0x0400808008001000,
    0x4440808008000400, 0x1002008004000280, 0x40024400300D1248, 0x0010020000408104,
    0x0101008200204200, 0x8020002040005000, 0x4100100080802000, 0x4008006A80100280,
    0x1020080080040080, 0x0004010040020040, 0x0018A12400080290, 0x6140004200008104,
    0x4000400020800090, 0x2020002080804000, 0x0000408202002010, 0x0080100501000820,
    0x0000800400800800, 0x000A200408014010, 0x0100800200800100, 0xA00800570200008C,
    0x008000406000C010, 0x1040100028002000, 0x0048200100110040, 0x0068490210030020,
    0x1009080005010010, 0x2142000804010100, 0x1001080110840002, 0x1801004400820001,
    0x010440208D020200, 0x0000400020008080, 0x0200200080100280, 0x0000100020090100,
    0x0204008008020480, 0x8104010040020040, 0x78000201B0080400, 0x0040800051002880,
    0x0050108001002041, 0x208A801100614003, 0x0006002042089082, 0x0011090004201001,
    0x1002001004200802, 0x0005000208040001, 0x0002002701AC0822, 0x000010250184004A,
];
const BISHOP_MAGICS: [u64; 64] = [
    0xC0A0012206040EA0, 0x8010228200420001, 0x0110008220400400, 0x02445C0080106000,
    0x0044042004008100, 0x0880900420408C05, 0x0201080110080002, 0x0000108094202000,
    0x0000042002040108, 0x0000623024110042, 0x0086100094811002, 0x0000044502002080,
    0x0100460211400040, 0x0008109004200004, 0x0202320084844000, 0x8040042421041009,
    0x201010C05102008C, 0x1020888208024080, 0x0108000C80290200, 0x8048000420425203,
    0x0005000090402000, 0x2080400201104100, 0x8820420111101000, 0x4AC0302208821802,
    0x000440001002A840, 0x2002200010041080, 0x1012080201004400, 0x8440040002410120,
    0x1090820084010400, 0x2084852012021000, 0x12040062C1011003, 0x02008205E1090080,
    0x088C102808042080, 0x0802102200904280, 0x8020209002080020, 0x2200080800060A00,
    0x20C0004010010100, 0x0802004100821003, 0x0008024400008080, 0x0000840102008090,
    0x0030A40420244007, 0x0A19084210011282, 0x0004082090019806, 0x6108004208020080,
    0x0081200410110100, 0x1040810701010208, 0x0282047832012080, 0x0010020099000020,
    0x000E010422400840, 0x10204208B0089090, 0x081004440C048000, 0x88C0180084040001,
    0x3100020803040080, 0x890070A041210C00, 0x0020200101010A09, 0x0004100240410400,
    0x0006004402080200, 0x0801062484042000, 0x00010002D7441004, 0x0810080000208800,
    0x0000020808030411, 0x1450001020014440, 0x004060081081A288, 0x0044011404108A00,
];

#[derive(Clone, Copy, Default)]
struct Magic {
    mask: Bitboard,
    magic: u64,
    shift: u32,
    offset: usize,
}

struct Tables {
    knight: [Bitboard; 64],
    king: [Bitboard; 64],
    pawn: [[Bitboard; 64]; 2],
    between: Vec<Bitboard>,
    line: Vec<Bitboard>,
    rook: [Magic; 64],
    bishop: [Magic; 64],
    sliders: Vec<Bitboard>,
}

static TABLES: OnceLock<Tables> = OnceLock::new();

#[inline(always)]
fn tables() -> &'static Tables {
    TABLES.get_or_init(build)
}

fn offset(square: Square, step: (i8, i8)) -> Option<Square> {
    let file = (square % 8) as i8 + step.0;
    let rank = (square / 8) as i8 + step.1;
    ((0..8).contains(&file) && (0..8).contains(&rank)).then_some((rank * 8 + file) as Square)
}

fn steps(square: Square, list: &[(i8, i8)]) -> Bitboard {
    list.iter().filter_map(|&s| offset(square, s)).fold(0, |b, s| b | bit(s))
}

fn ray_attacks(square: Square, occupied: Bitboard, dirs: &[(i8, i8)]) -> Bitboard {
    let mut out = 0;
    for &dir in dirs {
        let mut current = square;
        while let Some(next) = offset(current, dir) {
            out |= bit(next);
            if occupied & bit(next) != 0 {
                break;
            }
            current = next;
        }
    }
    out
}

/// Appends the attack slots of one square to `table`, checking the magic as it goes.
fn fill(square: Square, dirs: &[(i8, i8)], magic: u64, table: &mut Vec<Bitboard>) -> Magic {
    let rank = RANK_1 << (square / 8 * 8);
    let file = FILE_A << (square % 8);
    let edges = ((RANK_1 | RANK_1 << 56) & !rank) | ((FILE_A | FILE_A << 7) & !file);
    let mask = ray_attacks(square, 0, dirs) & !edges;
    let shift = 64 - mask.count_ones();
    let start = table.len();
    table.resize(start + (1 << mask.count_ones()), 0);

    let mut occupied = 0u64;
    loop {
        let attacks = ray_attacks(square, occupied, dirs);
        let slot = &mut table[start + (occupied.wrapping_mul(magic) >> shift) as usize];
        // Zero marks an unused slot: a slider always attacks something.
        assert!(*slot == 0 || *slot == attacks, "magic for square {square} collides");
        *slot = attacks;
        occupied = occupied.wrapping_sub(mask) & mask;
        if occupied == 0 {
            return Magic { mask, magic, shift, offset: start };
        }
    }
}

fn build() -> Tables {
    let mut sliders = Vec::with_capacity(107_648);
    let rook = std::array::from_fn(|s| fill(s as Square, &ROOK_DIRS, ROOK_MAGICS[s], &mut sliders));
    let bishop =
        std::array::from_fn(|s| fill(s as Square, &BISHOP_DIRS, BISHOP_MAGICS[s], &mut sliders));

    let mut between = vec![0; 4096];
    let mut line = vec![0; 4096];
    for a in 0..64u8 {
        for dirs in [&ROOK_DIRS, &BISHOP_DIRS] {
            for b in Squares(ray_attacks(a, 0, dirs)) {
                let index = a as usize * 64 + b as usize;
                between[index] = ray_attacks(a, bit(b), dirs) & ray_attacks(b, bit(a), dirs);
                line[index] =
                    ray_attacks(a, 0, dirs) & ray_attacks(b, 0, dirs) | bit(a) | bit(b);
            }
        }
    }

    Tables {
        knight: std::array::from_fn(|s| steps(s as Square, &KNIGHT_STEPS)),
        king: std::array::from_fn(|s| steps(s as Square, &KING_STEPS)),
        pawn: [
            std::array::from_fn(|s| steps(s as Square, &[(1, 1), (-1, 1)])),
            std::array::from_fn(|s| steps(s as Square, &[(1, -1), (-1, -1)])),
        ],
        between,
        line,
        rook,
        bishop,
        sliders,
    }
}

#[inline(always)]
fn lookup(t: &Tables, m: &Magic, occupied: Bitboard) -> Bitboard {
    let index = ((occupied & m.mask).wrapping_mul(m.magic) >> m.shift) as usize;
    // SAFETY: the shift leaves exactly as many bits as the slots reserved at `offset`.
    unsafe { *t.sliders.get_unchecked(m.offset + index) }
}

#[inline(always)]
pub fn knight(square: Square) -> Bitboard {
    tables().knight[square as usize & 63]
}
#[inline(always)]
pub fn king(square: Square) -> Bitboard {
    tables().king[square as usize & 63]
}
/// Squares attacked by a pawn of `color` standing on `square`.
#[inline(always)]
pub fn pawn(color: usize, square: Square) -> Bitboard {
    tables().pawn[color & 1][square as usize & 63]
}
#[inline(always)]
pub fn bishop(square: Square, occupied: Bitboard) -> Bitboard {
    let t = tables();
    lookup(t, &t.bishop[square as usize & 63], occupied)
}
#[inline(always)]
pub fn rook(square: Square, occupied: Bitboard) -> Bitboard {
    let t = tables();
    lookup(t, &t.rook[square as usize & 63], occupied)
}
#[inline(always)]
pub fn queen(square: Square, occupied: Bitboard) -> Bitboard {
    bishop(square, occupied) | rook(square, occupied)
}
/// Attacks of any non-pawn piece type.
#[inline(always)]
pub fn piece(kind: usize, square: Square, occupied: Bitboard) -> Bitboard {
    match kind {
        KNIGHT => knight(square),
        BISHOP => bishop(square, occupied),
        ROOK => rook(square, occupied),
        QUEEN => queen(square, occupied),
        _ => king(square),
    }
}
/// Squares strictly between two aligned squares, otherwise empty.
#[inline(always)]
pub fn between(a: Square, b: Square) -> Bitboard {
    tables().between[a as usize * 64 + b as usize]
}
/// The full line through two aligned squares, otherwise empty.
#[inline(always)]
pub fn line(a: Square, b: Square) -> Bitboard {
    tables().line[a as usize * 64 + b as usize]
}
