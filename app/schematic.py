"""Interactive animated SVG schematic for the 180nm 6T SRAM cell."""

from __future__ import annotations


FAULT_SPECS = {
    0: {
        "title": "Healthy 6T Cell (Baseline Reference)",
        "target": "Nominal balanced latch (M1–M6)",
        "sweep": "Reference corner at each PVT point",
        "physics": (
            "Cross-coupled inverters (M2/M3 driving Q; M1/M4 driving Qb) hold bistable logic "
            "states with matched static noise margin and sub-nA quiescent standby current."
        ),
        "signature": "All normalized ratios cluster near 1.00; hold/write/read checks pass across corners.",
    },
    1: {
        "title": "Class 1 · Resistive Open Fault",
        "target": "Series resistance on access path M5 (BL–Q) or M6 (BLB–Qb)",
        "sweep": "R_open ∈ {200 Ω, 500 Ω, 1 kΩ, 2 kΩ, 5 kΩ, 10 kΩ}",
        "physics": (
            "Added series path resistance throttles bitline charge/discharge current during write "
            "and read-strobe phases, sharply inflating write delay (t_write) and collapsing bitline swing (ΔV_BL)."
        ),
        "signature": "t_write_norm rises sharply (>1.3x to >100x); dv_bl_norm drops; read SNM stays high or slightly elevated.",
    },
    2: {
        "title": "Class 2 · Bridging Fault (Q–Qb Shunt)",
        "target": "Resistive shunt R_bridge between storage nodes Q and Qb",
        "sweep": "R_bridge ∈ {500 Ω, 1 kΩ, 2 kΩ, 5 kΩ, 10 kΩ}",
        "physics": (
            "A resistive path directly couples complementary nodes Q and Qb, creating a continuous "
            "VDD-to-GND crowbar leakage path in standby and fighting regenerative latch feedback."
        ),
        "signature": "iddq_norm surges by orders of magnitude; snm_hold_norm and snm_read_norm collapse.",
    },
    3: {
        "title": "Class 3 · Vth Drift (Storage Pair M1–M4)",
        "target": "Threshold voltage shift |ΔV_TO| on latch transistors M1–M4",
        "sweep": "|ΔV_TO| ∈ {+5%, +10%, +15%, +20%, +25%, +30%}",
        "physics": (
            "Aging/NBTI/PBTI-like threshold elevation weakens latch pull-up (M1, M2) and pull-down "
            "(M3, M4) drive strength simultaneously, lowering switching trip-point noise margins."
        ),
        "signature": "snm_hold_norm and snm_read_norm degrade noticeably while write delay may slightly improve.",
    },
    4: {
        "title": "Class 4 · Vth Drift (Access Pair M5–M6)",
        "target": "Threshold voltage shift |ΔV_TO| on access NMOS M5 & M6",
        "sweep": "|ΔV_TO| ∈ {+5%, +10%, +15%, +20%, +25%, +30%}",
        "physics": (
            "Higher access-NMOS threshold reduces pass-gate overdrive (V_WL − V_TH), degrading "
            "bitline drive during read/write while shielding Q/Qb from read-disturb."
        ),
        "signature": "t_write_norm rises moderately, dv_bl_norm drops moderately, and snm_read_norm tends to increase.",
    },
}


def render_sram_schematic_svg(fault_class: int) -> str:
    """Return an animated, netlist-accurate SVG schematic for the selected fault class."""
    c_wire = "#64748B"
    c_label = "#CBD5E1"
    c_muted = "#64748B"
    c_cyan = "#38BDF8"
    c_emerald = "#10B981"
    c_amber = "#F59E0B"
    c_rose = "#F43F5E"
    c_violet = "#A78BFA"

    # Per-transistor highlight styles
    def dev_style(dev: str) -> tuple[str, str, str]:
        # Returns (stroke, fill, extra_class)
        if fault_class == 0:
            return c_cyan, "rgba(56, 189, 248, 0.08)", ""
        if fault_class == 1 and dev in {"M5", "M6"}:
            return c_amber, "rgba(245, 158, 11, 0.16)", "fault-pulse"
        if fault_class == 3 and dev in {"M1", "M2", "M3", "M4"}:
            return c_cyan, "rgba(56, 189, 248, 0.22)", "fault-pulse"
        if fault_class == 4 and dev in {"M5", "M6"}:
            return c_violet, "rgba(167, 139, 250, 0.20)", "fault-pulse"
        return "#475569", "rgba(30, 41, 59, 0.45)", ""

    m1_s, m1_f, m1_c = dev_style("M1")
    m2_s, m2_f, m2_c = dev_style("M2")
    m3_s, m3_f, m3_c = dev_style("M3")
    m4_s, m4_f, m4_c = dev_style("M4")
    m5_s, m5_f, m5_c = dev_style("M5")
    m6_s, m6_f, m6_c = dev_style("M6")

    # Fault overlay elements
    overlays = []
    if fault_class == 0:
        overlays.append(
            """
            <path d="M 275 110 L 275 235" class="flow-healthy" fill="none" stroke="#10B981" stroke-width="2" stroke-dasharray="6 6" opacity="0.55"/>
            <path d="M 445 110 L 445 235" class="flow-healthy" fill="none" stroke="#10B981" stroke-width="2" stroke-dasharray="6 6" opacity="0.55"/>
            <rect x="255" y="162" width="210" height="26" rx="5" fill="#0F2922" stroke="#10B981" stroke-width="1"/>
            <text x="360" y="179" text-anchor="middle" fill="#34D399" font-size="11" font-family="IBM Plex Mono, monospace">BALANCED LATCH · NOMINAL</text>
            """
        )
    elif fault_class == 1:
        overlays.append(
            """
            <!-- Series resistive open on M5/M6 access paths -->
            <rect x="84" y="159" width="46" height="22" rx="4" fill="#2A1D08" stroke="#F59E0B" stroke-width="1.6"/>
            <polyline points="88,170 94,164 100,176 106,164 112,176 118,164 125,170" fill="none" stroke="#FBBF24" stroke-width="1.8"/>
            <text x="107" y="150" text-anchor="middle" fill="#FBBF24" font-size="10.5" font-family="IBM Plex Mono, monospace">R_open</text>
            <path d="M 55 170 L 275 170" class="flow-fault" fill="none" stroke="#F59E0B" stroke-width="2.2" stroke-dasharray="5 5"/>
            <text x="605" y="150" text-anchor="middle" fill="#94A3B8" font-size="10" font-family="IBM Plex Mono, monospace">or on M6</text>
            """
        )
    elif fault_class == 2:
        overlays.append(
            """
            <!-- Shunt bridging resistor directly between Q and Qb -->
            <line x1="275" y1="170" x2="328" y2="170" stroke="#F43F5E" stroke-width="2"/>
            <line x1="392" y1="170" x2="445" y2="170" stroke="#F43F5E" stroke-width="2"/>
            <rect x="328" y="156" width="64" height="28" rx="5" fill="#2D0C16" stroke="#F43F5E" stroke-width="1.8" class="fault-pulse"/>
            <polyline points="334,170 340,162 348,178 356,162 364,178 372,162 380,178 386,170" fill="none" stroke="#FB7185" stroke-width="2"/>
            <path d="M 275 170 L 445 170" class="flow-fault" fill="none" stroke="#FB7185" stroke-width="2.2" stroke-dasharray="6 5"/>
            <text x="360" y="147" text-anchor="middle" fill="#FB7185" font-size="11" font-weight="600" font-family="IBM Plex Mono, monospace">R_bridge (500 Ω – 10 kΩ)</text>
            <text x="360" y="198" text-anchor="middle" fill="#FDA4AF" font-size="10" font-family="IBM Plex Mono, monospace">I_DDQ crowbar leakage</text>
            """
        )
    elif fault_class == 3:
        overlays.append(
            """
            <rect x="242" y="156" width="236" height="28" rx="5" fill="#0B2436" stroke="#38BDF8" stroke-width="1.3"/>
            <text x="360" y="174" text-anchor="middle" fill="#7DD3FC" font-size="10.5" font-weight="600" font-family="IBM Plex Mono, monospace">|ΔV_TO| +5% to +30% on M1–M4</text>
            """
        )
    elif fault_class == 4:
        overlays.append(
            """
            <rect x="255" y="156" width="210" height="28" rx="5" fill="#1E1638" stroke="#A78BFA" stroke-width="1.3"/>
            <text x="360" y="174" text-anchor="middle" fill="#C4B5FD" font-size="10.5" font-weight="600" font-family="IBM Plex Mono, monospace">|ΔV_TO| +5% to +30% on M5–M6</text>
            """
        )

    overlay_html = "\n".join(overlays)

    raw_svg = f"""
    <div style="background:#0E1420; border:1px solid #243044; border-radius:10px; padding:12px 14px;">
      <svg viewBox="0 0 720 340" width="100%" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="6T SRAM Cell Schematic">
        <defs>
          <style>
            .flow-healthy {{ animation: dashMove 1.8s linear infinite; }}
            .flow-fault {{ animation: dashMove 0.9s linear infinite; }}
            .fault-pulse {{ animation: pulseStroke 1.6s ease-in-out infinite; }}
            @keyframes dashMove {{
              to {{ stroke-dashoffset: -24; }}
            }}
            @keyframes pulseStroke {{
              0%, 100% {{ stroke-opacity: 1; }}
              50% {{ stroke-opacity: 0.45; }}
            }}
          </style>
        </defs>

        <!-- Power & Ground Rails -->
        <line x1="190" y1="28" x2="530" y2="28" stroke="#38BDF8" stroke-width="2" stroke-opacity="0.65"/>
        <text x="360" y="17" text-anchor="middle" fill="#38BDF8" font-size="11.5" font-weight="600" font-family="IBM Plex Mono, monospace">VDD (0.9 V / 1.0 V / 1.1 V)</text>

        <line x1="190" y1="304" x2="530" y2="304" stroke="#64748B" stroke-width="2"/>
        <text x="360" y="324" text-anchor="middle" fill="#94A3B8" font-size="11" font-family="IBM Plex Mono, monospace">GND (0 V)</text>

        <!-- Wordline WL cleanly routed above M1/M2 -->
        <line x1="70" y1="50" x2="650" y2="50" stroke="#818CF8" stroke-width="1.6" stroke-dasharray="4 3"/>
        <text x="360" y="43" text-anchor="middle" fill="#A5B4FC" font-size="11" font-weight="600" font-family="IBM Plex Mono, monospace">WL (Wordline)</text>
        <line x1="185" y1="50" x2="185" y2="144" stroke="#818CF8" stroke-width="1.6"/>
        <line x1="535" y1="50" x2="535" y2="144" stroke="#818CF8" stroke-width="1.6"/>

        <!-- Bitlines BL and BLB -->
        <line x1="55" y1="54" x2="55" y2="286" stroke="#CBD5E1" stroke-width="2.2"/>
        <text x="55" y="44" text-anchor="middle" fill="#E6EDF3" font-size="12" font-weight="700" font-family="IBM Plex Mono, monospace">BL</text>
        <line x1="55" y1="170" x2="155" y2="170" stroke="{c_wire}" stroke-width="2"/>
        <line x1="215" y1="170" x2="275" y2="170" stroke="{c_wire}" stroke-width="2"/>

        <line x1="665" y1="54" x2="665" y2="286" stroke="#CBD5E1" stroke-width="2.2"/>
        <text x="665" y="44" text-anchor="middle" fill="#E6EDF3" font-size="12" font-weight="700" font-family="IBM Plex Mono, monospace">BLB</text>
        <line x1="445" y1="170" x2="505" y2="170" stroke="{c_wire}" stroke-width="2"/>
        <line x1="565" y1="170" x2="665" y2="170" stroke="{c_wire}" stroke-width="2"/>

        <!-- Vertical rails for Q (left, x=275) and Qb (right, x=445) -->
        <line x1="275" y1="28" x2="275" y2="304" stroke="{c_wire}" stroke-width="2"/>
        <line x1="445" y1="28" x2="445" y2="304" stroke="{c_wire}" stroke-width="2"/>

        <!-- Cross-coupling lines (Gate of M2/M3 from Qb; Gate of M1/M4 from Q) -->
        <path d="M 445 126 L 315 126 L 315 214 L 302 214" fill="none" stroke="#475569" stroke-width="1.4" stroke-dasharray="3 3"/>
        <path d="M 275 214 L 405 214 L 405 126 L 418 126" fill="none" stroke="#475569" stroke-width="1.4" stroke-dasharray="3 3"/>

        <!-- M2 (PMOS Pull-up on Q) -->
        <rect x="242" y="64" width="66" height="44" rx="6" fill="{m2_f}" stroke="{m2_s}" stroke-width="1.8" class="{m2_c}"/>
        <text x="275" y="83" text-anchor="middle" fill="#E6EDF3" font-size="11.5" font-weight="700" font-family="IBM Plex Mono, monospace">M2 PMOS</text>
        <text x="275" y="99" text-anchor="middle" fill="#94A3B8" font-size="9.5" font-family="IBM Plex Mono, monospace">W=360nm</text>

        <!-- M1 (PMOS Pull-up on Qb) -->
        <rect x="412" y="64" width="66" height="44" rx="6" fill="{m1_f}" stroke="{m1_s}" stroke-width="1.8" class="{m1_c}"/>
        <text x="445" y="83" text-anchor="middle" fill="#E6EDF3" font-size="11.5" font-weight="700" font-family="IBM Plex Mono, monospace">M1 PMOS</text>
        <text x="445" y="99" text-anchor="middle" fill="#94A3B8" font-size="9.5" font-family="IBM Plex Mono, monospace">W=360nm</text>

        <!-- M3 (NMOS Pull-down on Q) -->
        <rect x="242" y="232" width="66" height="44" rx="6" fill="{m3_f}" stroke="{m3_s}" stroke-width="1.8" class="{m3_c}"/>
        <text x="275" y="251" text-anchor="middle" fill="#E6EDF3" font-size="11.5" font-weight="700" font-family="IBM Plex Mono, monospace">M3 NMOS</text>
        <text x="275" y="267" text-anchor="middle" fill="#94A3B8" font-size="9.5" font-family="IBM Plex Mono, monospace">W=720nm</text>

        <!-- M4 (NMOS Pull-down on Qb) -->
        <rect x="412" y="232" width="66" height="44" rx="6" fill="{m4_f}" stroke="{m4_s}" stroke-width="1.8" class="{m4_c}"/>
        <text x="445" y="251" text-anchor="middle" fill="#E6EDF3" font-size="11.5" font-weight="700" font-family="IBM Plex Mono, monospace">M4 NMOS</text>
        <text x="445" y="267" text-anchor="middle" fill="#94A3B8" font-size="9.5" font-family="IBM Plex Mono, monospace">W=720nm</text>

        <!-- M5 (Access NMOS BL <-> Q) -->
        <rect x="155" y="144" width="60" height="52" rx="6" fill="{m5_f}" stroke="{m5_s}" stroke-width="1.8" class="{m5_c}"/>
        <text x="185" y="167" text-anchor="middle" fill="#E6EDF3" font-size="11.5" font-weight="700" font-family="IBM Plex Mono, monospace">M5</text>
        <text x="185" y="183" text-anchor="middle" fill="#94A3B8" font-size="9.5" font-family="IBM Plex Mono, monospace">540nm</text>

        <!-- M6 (Access NMOS Qb <-> BLB) -->
        <rect x="505" y="144" width="60" height="52" rx="6" fill="{m6_f}" stroke="{m6_s}" stroke-width="1.8" class="{m6_c}"/>
        <text x="535" y="167" text-anchor="middle" fill="#E6EDF3" font-size="11.5" font-weight="700" font-family="IBM Plex Mono, monospace">M6</text>
        <text x="535" y="183" text-anchor="middle" fill="#94A3B8" font-size="9.5" font-family="IBM Plex Mono, monospace">540nm</text>

        <!-- Storage Node Dots Q and Qb -->
        <circle cx="275" cy="170" r="6" fill="#0B0F17" stroke="#38BDF8" stroke-width="2.2"/>
        <text x="260" y="156" text-anchor="end" fill="#E6EDF3" font-size="13" font-weight="700" font-family="IBM Plex Mono, monospace">Q</text>

        <circle cx="445" cy="170" r="6" fill="#0B0F17" stroke="#38BDF8" stroke-width="2.2"/>
        <text x="460" y="156" text-anchor="start" fill="#E6EDF3" font-size="13" font-weight="700" font-family="IBM Plex Mono, monospace">Qb</text>

        <!-- Node capacitances annotation -->
        <text x="220" y="295" text-anchor="middle" fill="{c_muted}" font-size="9.5" font-family="IBM Plex Mono, monospace">C_Q = 1 fF</text>
        <text x="500" y="295" text-anchor="middle" fill="{c_muted}" font-size="9.5" font-family="IBM Plex Mono, monospace">C_Qb = 1 fF</text>
        <text x="110" y="324" text-anchor="middle" fill="{c_muted}" font-size="9.5" font-family="IBM Plex Mono, monospace">180nm CMOS · L=180nm</text>
        <text x="610" y="324" text-anchor="middle" fill="{c_muted}" font-size="9.5" font-family="IBM Plex Mono, monospace">LTspice LEVEL=1</text>

        <!-- Dynamic Fault Overlay -->
        {overlay_html}
      </svg>
    </div>
    """
    return "\n".join(line.strip() for line in raw_svg.splitlines() if line.strip())
