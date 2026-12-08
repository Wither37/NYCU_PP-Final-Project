import { type DesignSystem, type Page, type SlideMeta, useSlidePageNumber } from '@open-slide/core';
import type { CSSProperties, ReactNode } from 'react';

// Numbers on these pages come from report/main.tex (PR #7) and
// experiments/RESULTS.md; chart data from report/figures/data/*.dat.

export const design: DesignSystem = {
  palette: { bg: '#ffffff', text: '#161616', accent: '#1e8449' },
  fonts: {
    display:
      '"Inter", "Helvetica Neue", Arial, "Noto Sans TC", "PingFang TC", "Microsoft JhengHei", sans-serif',
    body: '"Inter", "Helvetica Neue", Arial, "Noto Sans TC", "PingFang TC", "Microsoft JhengHei", sans-serif',
  },
  typeScale: { hero: 96, body: 34 },
  radius: 10,
};

const mono = '"JetBrains Mono", "SFMono-Regular", Consolas, "Liberation Mono", monospace';
const muted = '#5f6368';
const dim = '#9aa0a6';
const rule = '#e3e3e3';
const panel = '#f6f7f6';

// One colour per strategy, the same as the report's figures (figures/style.tex).
const c = {
  resident: '#222222',
  sym: '#3b6fb6',
  stream: '#c0392b',
  recompute: '#1e8449',
  popcorn: '#e08a00',
  flash: '#8e44ad',
};

const fill: CSSProperties = {
  width: '100%',
  height: '100%',
  background: 'var(--osd-bg)',
  color: 'var(--osd-text)',
  fontFamily: 'var(--osd-font-body)',
  position: 'relative',
  boxSizing: 'border-box',
};

// ---------------------------------------------------------------- frame ---

const Footer = () => {
  const { current, total } = useSlidePageNumber();
  return (
    <div
      style={{
        position: 'absolute',
        left: 120,
        right: 120,
        bottom: 40,
        display: 'flex',
        justifyContent: 'space-between',
        fontSize: 22,
        color: dim,
        fontFamily: mono,
      }}
    >
      <span>Memory-scalable exact Kernel K-means · Group 6</span>
      <span>
        {String(current).padStart(2, '0')} / {String(total).padStart(2, '0')}
      </span>
    </div>
  );
};

const Frame = ({
  eyebrow,
  title,
  children,
}: {
  eyebrow: string;
  title: ReactNode;
  children: ReactNode;
}) => (
  <div style={{ ...fill, padding: '88px 120px 100px' }}>
    <div
      style={{
        fontSize: 24,
        letterSpacing: '0.16em',
        textTransform: 'uppercase',
        color: 'var(--osd-accent)',
        fontWeight: 700,
      }}
    >
      {eyebrow}
    </div>
    <h2
      style={{
        fontFamily: 'var(--osd-font-display)',
        fontSize: 60,
        fontWeight: 800,
        lineHeight: 1.15,
        margin: '14px 0 0',
        letterSpacing: '-0.01em',
      }}
    >
      {title}
    </h2>
    <div style={{ marginTop: 48 }}>{children}</div>
    <Footer />
  </div>
);

const Dot = ({ color }: { color: string }) => (
  <span
    style={{
      display: 'inline-block',
      width: 18,
      height: 18,
      borderRadius: 9,
      background: color,
      marginRight: 14,
      verticalAlign: 'middle',
      position: 'relative',
      top: -3,
    }}
  />
);

const Bullets = ({ children, size = 34 }: { children: ReactNode; size?: number }) => (
  <ul style={{ fontSize: size, lineHeight: 1.5, margin: 0, paddingLeft: 40 }}>{children}</ul>
);

const Li = ({ children }: { children: ReactNode }) => (
  <li style={{ marginBottom: 18, listStyle: 'none', position: 'relative' }}>
    <span
      style={{
        position: 'absolute',
        left: -34,
        top: '0.62em',
        width: 12,
        height: 12,
        background: 'var(--osd-accent)',
      }}
    />
    {children}
  </li>
);

const Code = ({ children }: { children: ReactNode }) => (
  <span style={{ fontFamily: mono, fontSize: '0.88em' }}>{children}</span>
);

// ---------------------------------------------------------------- pages ---

const Cover: Page = () => (
  <div
    style={{
      ...fill,
      padding: '0 140px',
      display: 'flex',
      flexDirection: 'column',
      justifyContent: 'center',
    }}
  >
    <div style={{ fontSize: 26, letterSpacing: '0.16em', color: 'var(--osd-accent)', fontWeight: 700 }}>
      PP-F26 FINAL PROJECT · GROUP 6
    </div>
    <h1
      style={{
        fontFamily: 'var(--osd-font-display)',
        fontSize: 'var(--osd-size-hero)',
        fontWeight: 850,
        lineHeight: 1.08,
        margin: '36px 0 40px',
        letterSpacing: '-0.02em',
        maxWidth: 1600,
      }}
    >
      Memory-Scalable Exact Kernel K‑means on a Single GPU
    </h1>
    <p style={{ fontSize: 38, color: muted, margin: 0, maxWidth: 1500, lineHeight: 1.4 }}>
      Four hand-written CUDA strategies for when the kernel matrix does not fit
    </p>
    <div style={{ display: 'flex', gap: 72, marginTop: 88, fontSize: 30 }}>
      <Member name="賴邑城" id="112550009" />
      <Member name="周廷威" id="112550013" />
      <Member name="張程翔" id="112550205" />
    </div>
    <div style={{ height: 6, width: 160, background: 'var(--osd-accent)', marginTop: 64 }} />
  </div>
);

const Member = ({ name, id }: { name: string; id: string }) => (
  <div>
    <div style={{ fontWeight: 700 }}>{name}</div>
    <div style={{ fontFamily: mono, fontSize: 24, color: muted, marginTop: 6 }}>{id}</div>
  </div>
);

const BigStat = ({ value, label, color }: { value: string; label: string; color: string }) => (
  <div style={{ borderLeft: `6px solid ${color}`, paddingLeft: 32 }}>
    <div style={{ fontSize: 88, fontWeight: 800, lineHeight: 1.05, color }}>{value}</div>
    <div style={{ fontSize: 30, color: muted, marginTop: 12, lineHeight: 1.4 }}>{label}</div>
  </div>
);

const Problem: Page = () => (
  <Frame eyebrow="The problem" title="Exact Kernel K-means needs the whole n × n matrix K">
    <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 96 }}>
      <div>
        <div
          style={{
            fontFamily: mono,
            fontSize: 38,
            background: panel,
            padding: '28px 36px',
            borderRadius: 'var(--osd-radius)',
          }}
        >
          K[i][l] = (x<sub>i</sub>·x<sub>l</sub> + 1)²
        </div>
        <Bullets>
          <Li>
            <b>4n² bytes</b>, read again in every iteration
          </Li>
          <Li>Finds clusters plain K-means cannot separate</Li>
          <Li>
            <b>Popcorn</b> (state of the art, one GPU) keeps K resident on the GPU
          </Li>
          <Li>Its authors' route to larger n is multi-GPU</Li>
        </Bullets>
        <div style={{ height: 24 }} />
      </div>
      <div style={{ display: 'flex', flexDirection: 'column', gap: 64, paddingTop: 8 }}>
        <BigStat value="23.15 GiB" label="K alone for Acoustic (n = 78,823), the largest set in Popcorn's paper" color={c.stream} />
        <BigStat value="n ≈ 107k" label="largest n whose K fits a 48 GB RTX A6000 (90% budget)" color={c.resident} />
      </div>
    </div>
    <p style={{ fontSize: 36, marginTop: 40, fontWeight: 600 }}>
      Question: on <span style={{ color: 'var(--osd-accent)' }}>one</span> GPU, what does it cost to go past that limit?
    </p>
  </Frame>
);

const StrategyCard = ({
  color,
  tag,
  name,
  where,
  bytes,
  bound,
}: {
  color: string;
  tag: string;
  name: string;
  where: string;
  bytes: string;
  bound: string;
}) => (
  <div
    style={{
      borderTop: `8px solid ${color}`,
      background: panel,
      borderRadius: 'var(--osd-radius)',
      padding: '32px 32px 36px',
      display: 'flex',
      flexDirection: 'column',
      gap: 18,
    }}
  >
    <div style={{ fontSize: 52, fontWeight: 800, color, lineHeight: 1 }}>{tag}</div>
    <div style={{ fontSize: 32, fontWeight: 700, marginTop: -6 }}>{name}</div>
    <div style={{ fontSize: 28, lineHeight: 1.4, minHeight: 118 }}>{where}</div>
    <div style={{ fontFamily: mono, fontSize: 30 }}>{bytes}</div>
    <div style={{ fontSize: 26, color: muted }}>bound by</div>
    <div style={{ fontSize: 30, fontWeight: 700, marginTop: -10 }}>{bound}</div>
  </div>
);

const Strategies: Page = () => (
  <Frame eyebrow="Proposed solution" title="Four ways to compute the same quantity S">
    <div style={{ fontSize: 32, color: muted, marginTop: -16 }}>
      All four compute <Code>S[i][j] = Σ K[i][l] over l in cluster j</Code>; the rest is shared.
    </div>
    <div style={{ display: 'grid', gridTemplateColumns: 'repeat(4, 1fr)', gap: 32, marginTop: 36 }}>
      <StrategyCard color={c.resident} tag="In-memory" name="Full K" where="Full K on the GPU, like Popcorn, with our own kernels" bytes="4n² on GPU" bound="GPU memory" />
      <StrategyCard color={c.sym} tag="S1" name="Symmetric tiles" where="Upper-triangle tiles on the GPU, each used twice" bytes="2n² on GPU" bound="GPU memory (√2 more n)" />
      <StrategyCard color={c.stream} tag="S2" name="Host streaming" where="Triangle in pinned host RAM, streamed over PCIe every iteration" bytes="2n² on host" bound="PCIe bandwidth" />
      <StrategyCard color={c.recompute} tag="S3" name="Fused recompute" where="K never stored: tiles rebuilt from X and folded into S" bytes="O(n(d + k))" bound="FP32 throughput" />
    </div>
    <div style={{ fontSize: 28, color: muted, marginTop: 32, lineHeight: 1.5 }}>
      One interface (<Code>setup</Code> / <Code>compute_S</Code>) · every allocation through a budget object (0.9 × 24 or
      48 GB) · all validated against a double-precision OpenMP reference
    </div>
  </Frame>
);

const StoredK: Page = () => (
  <Frame eyebrow="How parallelization is done · in-memory and S1" title="One warp per row, k bins in shared memory">
    <div style={{ display: 'grid', gridTemplateColumns: '1.25fr 1fr', gap: 80 }}>
      <Bullets size={32}>
        <Li>
          <b>Build K:</b> shared-memory tiled XXᵀ, 64×64 tiles, 4×4 outputs per thread
        </Li>
        <Li>
          <b>Accumulate:</b> a warp reads one row coalesced, 4 loads in flight, and adds each value into
          bin c(l) with a shared-memory atomic
        </Li>
        <Li>
          <b>S1:</b> a mirrored column kernel (32 columns × 8 row groups) reuses each tile, conflict-free
        </Li>
        <Li>
          <b>Assignment:</b> one warp per point, shuffle argmin, distances in double, ties to the smaller index
        </Li>
      </Bullets>
      <div
        style={{
          background: panel,
          borderRadius: 'var(--osd-radius)',
          padding: '36px 40px',
          alignSelf: 'start',
        }}
      >
        <div style={{ fontSize: 26, color: muted, letterSpacing: '0.08em' }}>WHAT IT COSTS</div>
        <div style={{ fontSize: 30, lineHeight: 1.5, marginTop: 18 }}>
          At k = 10, many lanes hit the same bin and serialise:
        </div>
        <div style={{ fontSize: 30, lineHeight: 1.5, marginTop: 18 }}>
          <Dot color={c.popcorn} />
          Popcorn's SpMM is <b>19–27% faster</b>
        </div>
        <div style={{ fontSize: 30, lineHeight: 1.5, marginTop: 12 }}>
          <Dot color={c.resident} />
          at k ≥ 50 bins rarely collide: <b>ours is faster</b>, 98% of DRAM bandwidth
        </div>
        <div style={{ fontSize: 28, lineHeight: 1.5, marginTop: 24, color: muted }}>
          Lesson: the label-indexed accumulation, not the arithmetic, is the hard part.
        </div>
      </div>
    </div>
  </Frame>
);

// S2 timeline, A6000, n = 40k, d = 50, k = 10: Nsight Systems, iteration 2,
// ms from the start of the S phase (report/figures/data/s2_timeline_nbuf*.dat).
type Seg = [number, number, number]; // lane (1 copy, 0 kernels), start, end
const tl3: Seg[] = [
  [1, 21.1334, 23.7621], [1, 23.7648, 25.7987], [1, 25.8011, 28.4748], [1, 28.4773, 31.0705],
  [1, 31.0731, 33.6992], [1, 33.7018, 36.3422], [1, 18.493, 21.1308],
  [0, 21.1346, 21.3181], [0, 21.3215, 21.4623], [0, 23.7668, 23.9486], [0, 23.9512, 24.0892],
  [0, 25.8027, 25.9429], [0, 25.9452, 26.0415], [0, 28.4791, 28.6686], [0, 31.0748, 31.2568],
  [0, 31.2603, 31.3986], [0, 33.7028, 33.8881], [0, 33.8903, 34.0266],
];
const tl1: Seg[] = [
  [1, 19.5737, 22.0736], [1, 22.3999, 24.8973], [1, 25.2272, 27.1325], [1, 27.3796, 29.8631],
  [1, 30.0605, 32.5436], [1, 32.8795, 35.3661],
  [0, 22.076, 22.261], [0, 22.2616, 22.3983], [0, 24.8997, 25.0836], [0, 25.0842, 25.2231],
  [0, 27.1348, 27.2757], [0, 27.2764, 27.3728], [0, 29.8656, 30.0573], [0, 32.5459, 32.7296],
  [0, 32.7304, 32.8713],
];

const Timeline = ({ segs, label, span }: { segs: Seg[]; label: string; span: string }) => {
  const x0 = 21;
  const x1 = 34;
  const W = 1080;
  const left = 190;
  const sx = (t: number) => left + ((Math.min(Math.max(t, x0), x1) - x0) / (x1 - x0)) * W;
  return (
    <svg width={left + W + 10} height={170} style={{ display: 'block' }}>
      <text x={left} y={30} fontSize={28} fontWeight={700} fill="#161616">
        {label}
      </text>
      <text x={left + W} y={30} fontSize={26} fill={muted} textAnchor="end">
        {span}
      </text>
      <text x={left - 20} y={84} fontSize={24} fill={muted} textAnchor="end">
        H2D copy
      </text>
      <text x={left - 20} y={138} fontSize={24} fill={muted} textAnchor="end">
        kernels
      </text>
      <rect x={left} y={52} width={W} height={106} fill="none" stroke={rule} />
      {segs
        .filter((s) => s[2] > x0 && s[1] < x1)
        .map((s) => (
          <rect
            key={`${s[0]}-${s[1]}`}
            x={sx(s[1])}
            y={s[0] === 1 ? 62 : 116}
            width={Math.max(sx(s[2]) - sx(s[1]), 2)}
            height={34}
            fill={s[0] === 1 ? '#8f8f8f' : c.stream}
          />
        ))}
    </svg>
  );
};

const StatLine = ({ value, label }: { value: string; label: string }) => (
  <div style={{ marginBottom: 34 }}>
    <div style={{ fontSize: 60, fontWeight: 800, color: c.stream, lineHeight: 1.1 }}>{value}</div>
    <div style={{ fontSize: 27, color: muted, lineHeight: 1.35, marginTop: 6 }}>{label}</div>
  </div>
);

const Streaming: Page = () => (
  <Frame eyebrow="How parallelization is done · S2 host streaming" title="A ring of 3 buffers keeps PCIe busy">
    <div style={{ fontSize: 30, color: muted, marginTop: -16, lineHeight: 1.45 }}>
      4096² tiles in 1 GiB pinned chunks · tile t → buffer t mod 3, each with its own stream: copy, then row + column
      kernels
    </div>
    <div style={{ display: 'grid', gridTemplateColumns: '1300px 1fr', gap: 40, marginTop: 40 }}>
      <div>
        <Timeline segs={tl3} label="3 buffers" span="S phase 138.0 ms" />
        <div style={{ height: 28 }} />
        <Timeline segs={tl1} label="1 buffer" span="S phase 146.4 ms" />
        <div style={{ fontSize: 22, color: dim, marginLeft: 190, marginTop: 14, fontFamily: mono }}>
          13 ms of one iteration · A6000 · n = 40k, d = 50 · Nsight Systems 2025.6
        </div>
      </div>
      <div style={{ paddingTop: 12 }}>
        <StatLine value="99.5%" label="of kernel time runs under a copy" />
        <StatLine value="99.8%" label="copy engine busy" />
        <StatLine value="10×" label="slower than in-memory anyway: PCIe 25 GB/s vs DRAM 713 GB/s" />
      </div>
    </div>
  </Frame>
);

const Bar = ({
  label,
  ms,
  max,
  color,
  note,
}: {
  label: string;
  ms: number;
  max: number;
  color: string;
  note: string;
}) => (
  <div style={{ display: 'grid', gridTemplateColumns: '210px 1fr', alignItems: 'center', marginBottom: 22 }}>
    <div style={{ fontSize: 30, fontWeight: 700 }}>{label}</div>
    <div style={{ display: 'flex', alignItems: 'center', gap: 18 }}>
      <div style={{ height: 44, width: (ms / max) * 520, background: color, borderRadius: 4 }} />
      <span style={{ fontFamily: mono, fontSize: 28 }}>{ms} ms</span>
      <span style={{ fontSize: 26, color: muted }}>{note}</span>
    </div>
  </div>
);

const Recompute: Page = () => (
  <Frame eyebrow="How parallelization is done · S3 fused recompute" title="Four designs, each prompted by a measurement">
    <div style={{ fontSize: 28, color: muted, marginTop: -16 }}>
      S time on the A6000, n = 40k, d = 50, k = 10 · in-memory reads its stored K in 13.4 ms
    </div>
    <div style={{ marginTop: 40 }}>
      <Bar label="v0" ms={28.1} max={28.1} color="#9fbfa9" note="atomics into 64 × k bins (proposal): atomic-bound" />
      <Bar label="v1" ms={19.8} max={28.1} color="#6fa682" note="columns sorted by cluster: one label per tile, no atomics" />
      <Bar label="v2" ms={10.8} max={28.1} color="#3f8e5c" note="128×128 register tile, 8×8 per thread, double-buffered" />
      <Bar label="v3" ms={10.1} max={28.1} color={c.recompute} note="L2-aware block order (default)" />
    </div>
    <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 48, marginTop: 30 }}>
      <div style={{ background: panel, borderRadius: 'var(--osd-radius)', padding: '28px 36px', fontSize: 29, lineHeight: 1.5 }}>
        <b>Sorting turns a scatter into a segmented sum.</b> Any k works, S is bitwise deterministic: at k = 1000,
        279 → 29.0 ms.
      </div>
      <div style={{ background: panel, borderRadius: 'var(--osd-radius)', padding: '28px 36px', fontSize: 29, lineHeight: 1.5 }}>
        <b>Too few row blocks to fill 84 SMs?</b> Split each sweep into P pieces with private partial sums, reduced in a
        fixed order.
      </div>
    </div>
  </Frame>
);

const Row = ({ cells, head, size = 30 }: { cells: ReactNode[]; head?: boolean; size?: number }) => (
  <tr>
    {cells.map((x, i) => (
      <td
        // biome-ignore lint/suspicious/noArrayIndexKey: fixed table columns
        key={i}
        style={{
          padding: '14px 22px',
          borderBottom: `2px solid ${rule}`,
          textAlign: i === 0 ? 'left' : 'right',
          fontWeight: head ? 700 : 400,
          color: head ? muted : undefined,
          fontSize: head ? 26 : size,
          whiteSpace: 'nowrap',
          fontFamily: i > 0 && !head ? mono : undefined,
        }}
      >
        {x}
      </td>
    ))}
  </tr>
);

const Profiling: Page = () => (
  <Frame eyebrow="Profiling" title="Counters found the high-d cliff: L2 thrashing">
    <div style={{ display: 'grid', gridTemplateColumns: '1.1fr 1fr', gap: 80 }}>
      <div>
        <div style={{ fontSize: 28, color: muted, marginBottom: 20 }}>
          Nsight Compute, RTX 4070 Ti, n = 40k, d = 1024
        </div>
        <table style={{ borderCollapse: 'collapse', width: '100%' }}>
          <tbody>
            <Row head cells={['', 'S3 v2', 'S3 v3 (L2 order)']} />
            <Row cells={['L2 hit rate', '49.3%', '97.0%']} />
            <Row cells={['DRAM traffic', '61.0 GB', '3.3 GB']} />
            <Row cells={['FMA pipe', '18.7%', '60.9%']} />
            <Row cells={['top stall', 'long scoreboard', 'not selected']} />
          </tbody>
        </table>
        <div style={{ fontSize: 30, marginTop: 30, lineHeight: 1.5 }}>
          Co-resident blocks each held a different row tile and overflowed L2. v3 schedules the P pieces of one row
          block together: <b>3.1× faster</b>.
        </div>
      </div>
      <div style={{ background: panel, borderRadius: 'var(--osd-radius)', padding: '36px 40px', alignSelf: 'start' }}>
        <div style={{ fontSize: 26, color: muted, letterSpacing: '0.08em' }}>A6000 ROOFLINE (OWN MICROBENCHMARKS)</div>
        <div style={{ fontSize: 64, fontWeight: 800, color: c.recompute, marginTop: 20 }}>16 TFLOP/s</div>
        <div style={{ fontSize: 28, color: muted, lineHeight: 1.4 }}>at d = 50, ≈ 50% of the 33.8 TFLOP/s FMA roof</div>
        <div style={{ fontSize: 29, lineHeight: 1.5, marginTop: 28 }}>
          Compute-bound everywhere (right of both ridge points). The gap is latency hiding with 2 blocks per SM; next
          step: a <Code>cp.async</Code> pipeline.
        </div>
      </div>
    </div>
  </Frame>
);

const Panel = ({ head, children }: { head: string; children: ReactNode }) => (
  <div style={{ background: panel, borderRadius: 'var(--osd-radius)', padding: '32px 40px 14px' }}>
    <div style={{ fontSize: 26, color: muted, letterSpacing: '0.08em', marginBottom: 22 }}>{head}</div>
    <Bullets size={29}>{children}</Bullets>
  </div>
);

const Setup: Page = () => (
  <Frame eyebrow="Experimental methodology" title="Platform and protocol">
    <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 48 }}>
      <Panel head="PLATFORM">
        <Li>
          <b>RTX A6000:</b> 48 GB, 84 SMs, 6 MB L2, PCIe 4.0 ×16 · CUDA 12.4, sm_86
        </Li>
        <Li>
          <b>Host:</b> 2× Xeon Gold 6448Y (64 cores), 1007 GiB RAM, shared server
        </Li>
        <Li>
          <b>Measured roofs:</b> 33.77 TFLOP/s FP32 FMA · 713 GB/s DRAM · 26.25 GB/s PCIe
        </Li>
        <Li>
          <b>Counters:</b> RTX 4070 Ti, Nsight Compute 2026.1
        </Li>
      </Panel>
      <Panel head="PROTOCOL">
        <Li>Synthetic blobs (n 10k–1M, d 2–3072, k 10–100) and Letter, Acoustic, MNIST, CIFAR-10</Li>
        <Li>30 iterations per run, as in Popcorn's evaluation; median of 3 interleaved repetitions (Popcorn: 10)</Li>
        <Li>Budgets of 24 and 48 GB (21.6 / 43.2 GiB usable), enforced on every allocation</Li>
        <Li>GPU idle (0% foreign load) before every reported run</Li>
      </Panel>
    </div>
    <div style={{ fontSize: 28, color: muted, marginTop: 36, lineHeight: 1.5 }}>
      Baselines: Popcorn (cuSPARSE, unmodified, CUDA 12.9) and its FlashKKM on the same GPU, inputs and budget · OpenMP
      on 64 threads
    </div>
  </Frame>
);

const Fits: Page = () => (
  <Frame eyebrow="Results" title="What fits, and how fast (n = 100k, d = 50, 48 GB)">
    <div style={{ display: 'grid', gridTemplateColumns: '1040px 1fr', gap: 64 }}>
      <div>
        <table style={{ borderCollapse: 'collapse', width: '100%' }}>
          <tbody>
            <Row head cells={['', 'GPU GiB', 'iter. ms', 'max n, 24 / 48 GB']} />
            <Row size={28} cells={[<><Dot color={c.resident} />In-memory</>, '37.3', '80.2', '76k / 107k']} />
            <Row size={28} cells={[<><Dot color={c.popcorn} />Popcorn</>, '37.3', '59.7', '76k / 107k']} />
            <Row size={28} cells={[<><Dot color={c.sym} />S1 symmetric tiles</>, '19.4', '95.0', '100k / 150k']} />
            <Row size={28} cells={[<><Dot color={c.stream} />S2 host streaming</>, '0.21*', '820', '479k (host)']} />
            <Row size={28} cells={[<><Dot color={c.recompute} /><b>S3 fused recompute</b></>, <b>0.074</b>, <b>60.7</b>, <b>no limit</b>]} />
            <Row size={28} cells={[<><Dot color={c.flash} />FlashKKM (TF32)</>, '0.066', '98.5', 'no limit']} />
          </tbody>
        </table>
        <div style={{ fontSize: 24, color: dim, marginTop: 20 }}>* plus 19.4 GiB pinned host memory</div>
      </div>
      <div style={{ display: 'flex', flexDirection: 'column', gap: 44 }}>
        <BigStat value="1/500" label="of Popcorn's memory, within 2.5% of its time for n ≥ 76k" color={c.recompute} />
        <BigStat value="10⁶ points" label="in 0.70 GiB: 30 iterations in 192 s" color={c.recompute} />
        <BigStat value="1.6×" label="faster than FlashKKM's tensor-core recompute at d = 50" color={c.flash} />
      </div>
    </div>
  </Frame>
);

// S3 time / alternative vs d (n = 40k, k = 10, 48 GB): report/figures/data/ratio_vs_d.dat
const vsStored: [number, number][] = [
  [2, 0.1875], [4, 0.1873], [8, 0.1932], [16, 0.3142], [26, 0.4692], [32, 0.5936], [50, 0.9777],
  [57, 1.1196], [64, 1.099], [100, 1.785], [128, 2.153], [256, 4.31], [512, 9.616], [737, 17.43],
  [1024, 29.88], [2048, 71.19], [3072, 113.0],
];
const vsStream: [number, number][] = [
  [2, 0.01415], [4, 0.01415], [8, 0.01425], [16, 0.02371], [26, 0.04313], [32, 0.04407], [50, 0.07327],
  [57, 0.08299], [64, 0.08339], [100, 0.1303], [128, 0.1623], [256, 0.3267], [512, 0.7505], [737, 1.341],
  [1024, 2.258], [2048, 5.558], [3072, 8.746],
];

const RatioChart = () => {
  const W = 1040;
  const H = 560;
  const L = 110;
  const T = 20;
  const lx = (d: number) => L + ((Math.log10(d) - Math.log10(2)) / (Math.log10(4096) - Math.log10(2))) * W;
  const ly = (r: number) => T + ((Math.log10(200) - Math.log10(r)) / (Math.log10(200) - Math.log10(0.01))) * H;
  const path = (pts: [number, number][]) => pts.map((p, i) => `${i ? 'L' : 'M'}${lx(p[0])},${ly(p[1])}`).join(' ');
  return (
    <svg width={L + W + 30} height={T + H + 70} style={{ display: 'block' }}>
      <rect x={L} y={ly(1)} width={W} height={ly(0.01) - ly(1)} fill="#eef6f0" />
      <text x={lx(1400)} y={ly(0.01) - 20} fontSize={26} fill={c.recompute} fontWeight={700} textAnchor="end">
        S3 faster
      </text>
      {[0.01, 0.1, 1, 10, 100].map((r) => (
        <g key={r}>
          <line x1={L} x2={L + W} y1={ly(r)} y2={ly(r)} stroke={r === 1 ? '#161616' : rule} strokeWidth={r === 1 ? 2 : 1} />
          <text x={L - 14} y={ly(r) + 8} fontSize={22} fill={muted} textAnchor="end">
            {r}
          </text>
        </g>
      ))}
      {[2, 8, 32, 128, 512, 2048].map((d) => (
        <text key={d} x={lx(d)} y={T + H + 34} fontSize={22} fill={muted} textAnchor="middle">
          {d}
        </text>
      ))}
      <text x={L + W / 2} y={T + H + 66} fontSize={24} fill={muted} textAnchor="middle">
        dimension d
      </text>
      <text x={24} y={T + H / 2} fontSize={24} fill={muted} textAnchor="middle" transform={`rotate(-90 24 ${T + H / 2})`}>
        time of S3 / time of alternative
      </text>
      <DatasetMark x={lx(16)} top={T} bottom={T + H} label="Letter" />
      <DatasetMark x={lx(50)} top={T} bottom={T + H} label="Acoustic" />
      <DatasetMark x={lx(780)} top={T} bottom={T + H} label="MNIST" />
      <DatasetMark x={lx(3072)} top={T} bottom={T + H} label="CIFAR-10" end />
      <path d={path(vsStored)} fill="none" stroke={c.popcorn} strokeWidth={5} />
      <path d={path(vsStream)} fill="none" stroke={c.stream} strokeWidth={5} />
      <circle cx={lx(55)} cy={ly(1)} r={10} fill="none" stroke="#161616" strokeWidth={3} />
      <circle cx={lx(597)} cy={ly(1)} r={10} fill="none" stroke="#161616" strokeWidth={3} />
    </svg>
  );
};

const DatasetMark = ({
  x,
  top,
  bottom,
  label,
  end,
}: { x: number; top: number; bottom: number; label: string; end?: boolean }) => (
  <g>
    <line x1={x} x2={x} y1={top} y2={bottom} stroke={dim} strokeDasharray="6 6" />
    <text x={end ? x - 8 : x + 8} y={top + 28} fontSize={22} fill={muted} textAnchor={end ? 'end' : 'start'}>
      {label}
    </text>
  </g>
);

const Crossover: Page = () => (
  <Frame eyebrow="Results" title="The dimension d decides: S3 wins below d ≈ 55">
    <div style={{ display: 'grid', gridTemplateColumns: '1180px 1fr', gap: 40, marginTop: -8 }}>
      <RatioChart />
      <div style={{ paddingTop: 20 }}>
        <div style={{ fontSize: 30, lineHeight: 1.45 }}>
          <Dot color={c.popcorn} />
          S3 vs fastest stored K
        </div>
        <div style={{ fontSize: 52, fontWeight: 800, margin: '4px 0 34px 32px' }}>d* ≈ 55</div>
        <div style={{ fontSize: 30, lineHeight: 1.45 }}>
          <Dot color={c.stream} />
          S3 vs S2
        </div>
        <div style={{ fontSize: 52, fontWeight: 800, margin: '4px 0 34px 32px' }}>d* ≈ 600</div>
        <div style={{ fontSize: 27, color: muted, lineHeight: 1.45 }}>
          Proposal predicted 57 and 737 with an assumed 19.35 TFLOP/s; we measure 16.
        </div>
        <div style={{ fontSize: 27, color: muted, lineHeight: 1.45, marginTop: 22 }}>
          Real data follows: S3 is fastest on Letter and Acoustic, stored K on MNIST and CIFAR-10.
        </div>
      </div>
    </div>
  </Frame>
);

const Metric = ({
  head,
  value,
  color,
  children,
}: {
  head: string;
  value: string;
  color: string;
  children: ReactNode;
}) => (
  <div style={{ background: panel, borderRadius: 'var(--osd-radius)', padding: '32px 36px', borderTop: `8px solid ${color}` }}>
    <div style={{ fontSize: 26, color: muted, letterSpacing: '0.08em' }}>{head}</div>
    <div style={{ fontSize: 76, fontWeight: 800, color, lineHeight: 1.1, marginTop: 16 }}>{value}</div>
    <div style={{ fontSize: 28, lineHeight: 1.5, marginTop: 18 }}>{children}</div>
  </div>
);

const Scaling: Page = () => (
  <Frame eyebrow="Results · parallelization metrics" title="Speedup, scalability and load balance">
    <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: 36 }}>
      <Metric head="OPENMP CPU, n = 20k, d = 50" value="19.3×" color={c.resident}>
        on 64 threads (243.5 → 12.6 ms). Efficiency 99% at 2 threads, 30% at 64, across two sockets.
      </Metric>
      <Metric head="GPU vs 64 CPU THREADS, DATASETS" value="3.0–9.5×" color={c.sym}>
        per iteration for the best GPU strategy; <b>2.6–37×</b> end to end, as the CPU spends 14.5–87.2 s building K.
      </Metric>
      <Metric head="SKEWED CLUSTERS (ZIPF), n = 40k" value="≤ 1.00×" color={c.recompute}>
        S time of S3 v3 relative to equal sizes: sorted columns leave no hot bin. In-memory slows by up to{' '}
        <b>3.94×</b>.
      </Metric>
    </div>
    <div style={{ fontSize: 28, color: muted, marginTop: 36, lineHeight: 1.5 }}>
      Scalability in n: S3's memory grows as O(n(d + k)), so it runs 10⁶ points in 0.70 GiB, where stored K stops at
      107k.
    </div>
  </Frame>
);

const Related = ({ name, what, ours }: { name: string; what: string; ours: string }) => (
  <tr>
    <td style={{ padding: '16px 24px 16px 0', borderBottom: `2px solid ${rule}`, fontSize: 28, fontWeight: 800, whiteSpace: 'nowrap', verticalAlign: 'top' }}>
      {name}
    </td>
    <td style={{ padding: '16px 24px', borderBottom: `2px solid ${rule}`, fontSize: 27, color: muted, lineHeight: 1.4, verticalAlign: 'top' }}>
      {what}
    </td>
    <td style={{ padding: '16px 0 16px 24px', borderBottom: `2px solid ${rule}`, fontSize: 27, lineHeight: 1.4, verticalAlign: 'top' }}>
      {ours}
    </td>
  </tr>
);

const RelatedWork: Page = () => (
  <Frame eyebrow="Related work" title="Where this sits">
    <table style={{ borderCollapse: 'collapse', width: '100%', marginTop: -12 }}>
      <tbody>
        <Related name="Popcorn (2025)" what="Sparse linear algebra; full K resident on one GPU" ours="Our in-memory baseline; S3 matches its speed below d ≈ 55 in 1/500 of the memory" />
        <Related name="FlashKKM (2026)" what="Recomputes K on tensor cores, TF32 / FP16" ours="S3 is exact FP32 on CUDA cores: 1.6× faster at d = 50; FlashKKM wins from d ≈ 100" />
        <Related name="Bellavita et al. (2026)" what="Communication-avoiding Kernel K-means on many GPUs" ours="We stay on one GPU and map when storing, streaming or recomputing wins" />
        <Related name="Baydoun et al. (2018)" what="Dense CPU/GPU Kernel K-means, scales poorly beyond k = 2" ours="Sorted columns handle any k (tested to 1024) without atomics" />
        <Related name="Kruliš & Kratochvíl (2020)" what="Classical K-means on GPUs: O(nkd), no K" ours="Different bottleneck; informed our warp-per-point argmin" />
        <Related name="Approximate methods" what="Sample K so that it fits, changing the answer" ours="We keep the algorithm exact and move where the data lives" />
      </tbody>
    </table>
  </Frame>
);

const Challenge = ({ title, body }: { title: string; body: string }) => (
  <div style={{ background: panel, borderRadius: 'var(--osd-radius)', padding: '28px 32px' }}>
    <div style={{ fontSize: 31, fontWeight: 800, lineHeight: 1.3 }}>{title}</div>
    <div style={{ fontSize: 26, color: muted, lineHeight: 1.45, marginTop: 12 }}>{body}</div>
  </div>
);

const Challenges: Page = () => (
  <Frame eyebrow="Challenges" title="What went wrong, and how we found out">
    <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: 28 }}>
      <Challenge title="Atomics, not FLOPs, bound the first S3 kernel" body="It was 2× slower than reading a stored K. Sorting the columns removed the conflict instead of tuning atomics." />
      <Challenge title="A cliff at high d" body="20 → 7 TFLOP/s on a 4070 Ti. Timings could not tell clock, power and memory apart; counters showed L2 thrashing." />
      <Challenge title="No counters on the shared server" body="ncu needs root there and its nsys is broken: counters on a 4070 Ti, nsys 2025.6 from NVIDIA's redist, own microbenchmarks." />
      <Challenge title="A busy, shared machine" body="GPUs got claimed mid-run; once 137 of 150 runs were discarded. Every run records the GPU load before and after." />
      <Challenge title="A host-memory hazard" body="An over-budget S2 run pinned 293 GiB of the shared host. Now the whole triangle is checked before pinning." />
      <Challenge title="Baselines that lie quietly" body="Popcorn loaded CUDA 12.4's cuSPARSE via LD_LIBRARY_PATH and crashed; a 32-bit index broke its printed objective." />
    </div>
  </Frame>
);

const Changes: Page = () => (
  <Frame eyebrow="Changes since the proposal" title="What changed, and why">
    <Bullets size={33}>
      <Li>
        <b>Done beyond plan:</b> S1 and the strategy selector (both stretch goals)
      </Li>
      <Li>
        <b>Measured, not assumed:</b> 16 TFLOP/s instead of 19.35, so the crossovers moved (S3 vs S2: 737 → ≈ 600)
      </Li>
      <Li>
        <b>Redesigned:</b> the proposal's atomic S3 kernel became sorted columns, in four steps
      </Li>
      <Li>
        <b>Added:</b> Popcorn and FlashKKM run as real baselines on the same GPU and inputs
      </Li>
      <Li>
        <b>Corrected:</b> Letter has d = 16, not 26 (26 is its number of classes)
      </Li>
      <Li>
        <b>Dropped:</b> the sliding-window baseline of Bellavita et al.; FlashKKM covers recompute
      </Li>
    </Bullets>
  </Frame>
);

const Person = ({ name, id, items }: { name: string; id: string; items: ReactNode }) => (
  <div style={{ background: panel, borderRadius: 'var(--osd-radius)', padding: '36px 36px 28px' }}>
    <div style={{ fontSize: 40, fontWeight: 800 }}>{name}</div>
    <div style={{ fontFamily: mono, fontSize: 24, color: muted, marginTop: 4 }}>{id}</div>
    <ul style={{ fontSize: 28, lineHeight: 1.45, paddingLeft: 30, marginTop: 24, marginBottom: 0 }}>{items}</ul>
  </div>
);

const Contributions: Page = () => (
  <Frame eyebrow="Contributions" title="Who did what">
    <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: 32 }}>
      <Person
        name="賴邑城"
        id="112550009"
        items={
          <>
            <Li>S3 fused recompute and its four design steps</Li>
            <Li>Roofline and profiling analysis</Li>
            <Li>A6000 measurement campaigns, experiment log</Li>
            <Li>Final report</Li>
          </>
        }
      />
      <Person
        name="周廷威"
        id="112550013"
        items={
          <>
            <Li>Shared framework: interface, driver, budgets, assignment</Li>
            <Li>CPU reference, in-memory, S1, S2</Li>
            <Li>Hardware microbenchmarks</Li>
            <Li>Nsight timeline analysis of S2</Li>
          </>
        }
      />
      <Person
        name="張程翔"
        id="112550205"
        items={
          <>
            <Li>Experiment pipeline: sweep, collect, plots</Li>
            <Li>Dataset conversion</Li>
            <Li>Cost model and strategy selector</Li>
            <Li>Popcorn and FlashKKM baselines</Li>
          </>
        }
      />
    </div>
  </Frame>
);

const Takeaway = ({ n, title, body }: { n: string; title: string; body: string }) => (
  <div style={{ display: 'grid', gridTemplateColumns: '90px 1fr', marginBottom: 40 }}>
    <div style={{ fontSize: 56, fontWeight: 800, color: 'var(--osd-accent)', lineHeight: 1 }}>{n}</div>
    <div>
      <div style={{ fontSize: 40, fontWeight: 800, lineHeight: 1.25 }}>{title}</div>
      <div style={{ fontSize: 30, color: muted, lineHeight: 1.45, marginTop: 8 }}>{body}</div>
    </div>
  </div>
);

const Conclusion: Page = () => (
  <Frame eyebrow="Conclusions" title="No single best strategy, but one parameter decides">
    <Takeaway n="1" title="Below d ≈ 55, recompute K (S3)" body="As fast as Popcorn's stored K with 1/500 of the memory, and no limit on n (10⁶ points in 0.7 GiB)." />
    <Takeaway n="2" title="Storing caps n; streaming (S2) costs 10×" body="107k (full) or 150k (triangle) on 48 GB; host RAM lifts the cap, PCIe sets the pace." />
    <Takeaway n="3" title="Accumulation is the hard part" body="Label-indexed sums, not arithmetic, throttled our first S3 kernel and still cost stored K at small k." />
    <div style={{ fontSize: 44, fontWeight: 800, marginTop: 16 }}>Thank you · Questions?</div>
  </Frame>
);

// ---------------------------------------------------------------- backup ---

const BackupDatasets: Page = () => (
  <Frame eyebrow="Backup" title="Real datasets: iteration time (ms), k = 10, 48 GB">
    <table style={{ borderCollapse: 'collapse', width: '100%' }}>
      <tbody>
        <Row head cells={['n × d', 'In-memory', 'S1', 'S2', 'S3', 'Popcorn', 'FlashKKM']} />
        <Row cells={['Letter 10.5k × 16', '1.13', '1.35', '11.6', <b>0.31</b>, '1.50', '1.73']} />
        <Row cells={['Acoustic 78.8k × 50', '44.5†', '56.1', '511', <b>37.9</b>, '39.3†', '62.0']} />
        <Row cells={['MNIST 60k × 780', '37.2', '40.1', '302', '502', <b>23.0†</b>, '–']} />
        <Row cells={['CIFAR-10 50k × 3072', '20.2', '24.4', '212', '1917', <b>16.4</b>, '–']} />
      </tbody>
    </table>
    <div style={{ fontSize: 28, color: muted, marginTop: 36, lineHeight: 1.5 }}>
      † does not fit a 24 GB budget (Popcorn needs a second n × n buffer when n/d ≤ 100) · – d above FlashKKM's limit on
      sm_86 · all our strategies agree with the double-precision reference on ≥ 99.4% of labels
    </div>
  </Frame>
);

const BackupSelector: Page = () => (
  <Frame eyebrow="Backup" title="Cost model and selector, tested on held-out runs">
    <div style={{ fontFamily: mono, fontSize: 32, background: panel, padding: '28px 36px', borderRadius: 'var(--osd-radius)' }}>
      T_in-mem ≈ 4n²/B_gpu · T_S2 ≈ 2n²/B_pcie · T_S3 ≈ 2n²d/F_eff(d)
    </div>
    <Bullets size={32}>
      <div style={{ height: 32 }} />
      <Li>Calibrated on the d sweep at n = 40k; tested on other n (39 configurations)</Li>
      <Li>
        Our strategies only: picks the measured fastest in <b>37 / 39</b>, mean regret 0.5%
      </Li>
      <Li>
        With Popcorn as a candidate: <b>26 / 39</b>, mean regret 2.5% (misses are near-ties)
      </Li>
      <Li>Predicted feasibility right in 120 / 120 configurations</Li>
      <Li>Weak spot: k ≥ 50, where in-memory's bandwidth rises with k</Li>
    </Bullets>
  </Frame>
);

const BackupSkew: Page = () => (
  <Frame eyebrow="Backup" title="Skewed clusters: S time relative to equal sizes">
    <div style={{ fontSize: 28, color: muted, marginTop: -16, marginBottom: 28 }}>
      n = 40k, d = 50, labels held at a Zipf(s) start; the largest cluster's share in the top row
    </div>
    <table style={{ borderCollapse: 'collapse', width: '100%' }}>
      <tbody>
        <Row head cells={['', 'k=10, s=1', 's=1.5', 's=3', 'k=100, s=1', 's=1.5', 's=3']} />
        <Row cells={['largest cluster', '35%', '51%', '84%', '20%', '42%', '83%']} />
        <Row cells={['in-memory', '1.60', '2.23', '3.50', '1.23', '2.13', '3.94']} />
        <Row cells={['S1', '1.31', '1.66', '2.40', '1.07', '1.45', '2.26']} />
        <Row cells={['S2', '1.01', '1.01', '1.02', '1.01', '1.02', '1.02']} />
        <Row cells={['S3 v0 (atomics)', '1.07', '1.17', '1.39', '1.06', '1.22', '1.62']} />
        <Row cells={[<b>S3 v3</b>, '1.00', '0.99', '0.99', '0.97', '1.00', '0.92']} />
      </tbody>
    </table>
  </Frame>
);

// 講稿：正式 16 頁，英文詞與數字各算 2 音節，合計約 2100 音節，以每分鐘 260 音節計約 8 分鐘，留約 2 分鐘換頁緩衝。
export const notes: (string | undefined)[] = [
  // 01 封面（約 20 秒）
  `大家好，我們是第 6 組。
我們的題目是：kernel matrix 大到放不進 GPU 時，能不能在一張卡上做精確的 Kernel K-means，又要付出什麼代價。`,

  // 02 問題（約 50 秒）
  `Kernel K-means 能分出線性分不開的群，代價是每一輪都要讀完整的 n×n kernel matrix K，大小 4n² bytes。
目前單 GPU 最快的 Popcorn 把 K 整個放在 GPU 上。但 K 長得很快：Popcorn 論文裡最大的 Acoustic，光 K 就 23 GiB；48 GB 的 A6000，n 最多也只到大約 10 萬 7 千。
Popcorn 作者的解法是多張 GPU。我們想問的是：只有一張卡時，要超過這個上限，各種做法分別要付出什麼代價？`,

  // 03 四種方法（約 60 秒）
  `每一輪真正需要的只有一個 n×k 的矩陣 S，也就是每個點對每個 cluster 的 kernel 值加總。四種方法只差在 S 怎麼算、K 放在哪裡。
In-memory：整個 K 放 GPU，跟 Popcorn 一樣，但用我們自己的 kernel。
S1，symmetric tiles：只存上三角，記憶體減半，但 n 只多根號 2 倍。
S2，host streaming：上三角放在主機記憶體，每輪透過 PCIe 傳上 GPU。
S3，fused recompute：完全不存 K，每輪從原始資料重算，算完直接累加進 S。
四種方法共用同一個介面，記憶體由預算物件強制控管，並用 double 精度的 CPU 版驗證。`,

  // 04 存 K 的平行化（約 45 秒）
  `先講存 K 的 in-memory 和 S1 怎麼平行化。建 K 是用 shared memory tiling 的矩陣乘法。
累加時一個 warp 負責一列：32 個 lane 連續讀取，依 label 用 shared memory atomic 加進 k 個 bin。S1 多一個 column 方向的 kernel，讓每塊 tile 用兩次。
代價是 k 小時很多 lane 搶同一個 bin，所以 k=10 時 Popcorn 的 SpMM 比我們快 19 到 27%；k 大於等於 50 時反而是我們快。`,

  // 05 S2（約 55 秒）
  `S2 的重點是讓 PCIe 不要停。上三角切成 4096 見方的 tile，GPU 上有 3 個 buffer、各有一條 stream：一條在算的時候，另外兩條繼續傳下一塊。
上面是 A6000 的 Nsight 時間軸：灰色傳輸幾乎完全連續，紅色 kernel 都藏在底下，99.5% 被蓋掉。下面只用 1 個 buffer，傳和算只能輪流，S 的時間多了 6%。
但即使重疊這麼好，它還是比 in-memory 慢 10 倍，因為 PCIe 只有 25 GB/s。它換到的是容量，不是速度。`,

  // 06 S3 演進（約 60 秒）
  `S3 是我們花最多力氣的地方，改了四版，每一版都是量測後才決定的。
v0 是 proposal 的設計，用 atomic 累加，結果比直接讀存好的 K 還慢一倍，瓶頸是 atomic，不是運算。
v1 每輪先把點依 cluster 排序，這樣每塊 tile 只有一個 label，累加變成單純的列加總，不用 atomic，結果也是 deterministic 的；k=1000 時從 279 降到 29 ms。
v2 換成 128×128 的 register tiling 加 double buffering；v3 調整 block 順序讓 L2 不被擠爆。d=50 從 28 ms 降到 10 ms。`,

  // 07 Profiling（約 45 秒）
  `v3 是 profiling 找出來的。4070 Ti 上 d 一大，效能從 20 掉到 7 TFLOP/s，光看時間分不出原因。
Nsight Compute 顯示 v2 的 L2 hit rate 只剩 49%，主要在等記憶體。原因是同時跑的 block 各拿不同資料，把 L2 擠爆了。v3 讓共用資料的 block 一起跑，hit rate 回到 97%，快 3.1 倍。
在 A6000 上，S3 是 compute-bound，跑到 16 TFLOP/s，約峰值一半；下一步是用 cp.async 改善 latency hiding。`,

  // 08 實驗平台（約 35 秒）
  `實驗平台是學校共用伺服器上的一張 RTX A6000，48 GB、PCIe 4.0。我們自己量到的上限是 FP32 33.8 TFLOP/s、記憶體 713 GB/s、PCIe 26 GB/s。效能計數器另外在 4070 Ti 上量。
每個 run 跑 30 輪，跟 Popcorn 的評估一樣；每組設定重複 3 次取中位數。記憶體預算 24 和 48 GB 由程式強制，每個 run 開始前 GPU 都是閒置的。`,

  // 09 結果：容量與速度（約 45 秒）
  `看結果：n=10 萬、d=50。In-memory 和 Popcorn 都要 37 GiB；S2 只用 0.2 GiB GPU，但慢 10 倍。
S3 只要 0.074 GiB，每輪 60.7 ms，跟 Popcorn 只差 2% 左右，記憶體卻是五百分之一。
而且 n 沒有上限：一百萬個點只用 0.7 GiB。在 d=50 時，也比 Popcorn 用 tensor core 重算的 FlashKKM 快 1.6 倍。`,

  // 10 交叉點（約 45 秒）
  `S3 什麼時候不划算？關鍵是維度 d，因為重算成本跟 d 成正比。
縱軸是 S3 時間除以其他方法，低於 1 就是 S3 比較快。橘線是跟最快的存 K 方法比，在 d 約 55 穿過 1；紅線是跟 S2 比，在約 600。
proposal 預測的是 57 和 737，差別來自實測運算速度 16 而非假設的 19.35 TFLOP/s。
真實資料也符合：Letter、Acoustic 是 S3 最快；MNIST、CIFAR-10 存 K 較快。`,

  // 11 平行化指標（約 40 秒）
  `平行化的指標：CPU 版用 OpenMP，64 執行緒加速 19.3 倍，效率從 2 執行緒的 99% 降到 64 執行緒的 30%，因為跨了兩顆 CPU。在真實資料上，最快的 GPU 方法每輪比 64 執行緒快 3 到 9.5 倍，端到端快 2.6 到 37 倍，因為 CPU 光建 K 就要十幾到八十幾秒。
負載平衡：cluster 大小很不平均時，in-memory 因為 atomic 搶同一個 bin 最多慢 3.9 倍；S3 排序後沒有熱點，完全不受影響。`,

  // 12 相關研究（約 35 秒）
  `相關研究：Popcorn 是我們的起點，K 整個放在 GPU 上。FlashKKM 跟 S3 一樣重算 K，但用 tensor core 和低精度；d=50 時我們快 1.6 倍，d 大於 100 左右換它快。Bellavita 他們用多張 GPU 解決記憶體問題，我們專注在單張卡。另外近似方法會抽樣 K、改變結果，我們維持精確解。`,

  // 13 困難（約 50 秒）
  `遇到的困難挑幾個講。
第一版 S3 卡在 atomic，我們用排序把衝突整個消掉。
高維度的效能懸崖，最後是靠 counter 才找到是 L2。
學校伺服器不能用 ncu，內建的 nsys 也壞掉，所以 counter 在組員的 4070 Ti 上量，時間軸用 NVIDIA 官方新版 nsys。
共用機器很吵，有一次 150 個 run 丟掉 137 個，所以每個 run 都記錄前後的 GPU 負載。
另外 S2 曾經一次 pin 了 293 GiB 主機記憶體，現在會先檢查。`,

  // 14 跟 proposal 的差異（約 35 秒）
  `跟 proposal 比：S1 和 selector 原本是 stretch goal，都完成了；運算速度改用實測值，交叉點跟著移動；S3 從 atomic 版換成排序版；另外把 Popcorn 和 FlashKKM 跑起來當 baseline；Letter 的維度更正為 16；sliding-window baseline 沒做，改由 FlashKKM 涵蓋。`,

  // 15 分工（約 20 秒）
  `分工：賴邑城負責 S3、profiling 和報告；周廷威負責共用框架、CPU 版、in-memory、S1、S2，以及 Nsight 分析；張程翔負責實驗流程、cost model、selector 和 baseline。`,

  // 16 結論（約 30 秒）
  `總結三點：第一，d 小於 55 左右就該用 S3 重算 K，一樣快，記憶體只要五百分之一。第二，存 K 會限制 n，S2 放主機記憶體要多付 10 倍時間。第三，真正困難的是依 label 的累加，不是運算。
謝謝大家，歡迎提問。`,

  // 17–19 備用頁（Q&A 用）
  `備用：真實資料集的完整時間。† 代表在 24 GB 預算下放不下。所有方法的 label 跟 double 精度參考版的一致率都在 99.4% 以上。`,
  `備用：cost model 只用 n=40k 的 d sweep 校正，再拿其他 n 的 39 組設定測試。只在我們的方法裡選：37 組選對，平均多花 0.5%；加入 Popcorn：26 組選對，平均也只多 2.5%，選錯的多半是幾乎打平。`,
  `備用：cluster 大小很不平均時，in-memory 和 S1 因為 atomic 搶同一個 bin，最多慢 3.9 倍；S3 v3 每個 block 都掃完所有 column，幾乎不受影響。`,
];

export const meta: SlideMeta = {
  title: 'Memory-Scalable Exact Kernel K-means on a Single GPU',
  createdAt: '2026-12-08T15:01:42.562Z',
};

export default [
  Cover,
  Problem,
  Strategies,
  StoredK,
  Streaming,
  Recompute,
  Profiling,
  Setup,
  Fits,
  Crossover,
  Scaling,
  RelatedWork,
  Challenges,
  Changes,
  Contributions,
  Conclusion,
  BackupDatasets,
  BackupSelector,
  BackupSkew,
] satisfies Page[];
