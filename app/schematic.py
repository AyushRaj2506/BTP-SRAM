"""Interactive, IEEE-style animated SVG schematic for the 180nm 6T SRAM cell."""

from __future__ import annotations


FAULT_SPECS = {
    0: {
        "title": "Healthy 6T Cell (Baseline Reference)",
        "target": "Nominal balanced latch (M1–M6)",
        "sweep": "Reference corner at each PVT point",
        "physics": (
            "Cross-coupled inverters (M2/M3 driving Q; M1/M4 driving Qb) hold bistable logic "
            "states with symmetric static noise margin and sub-nA quiescent standby current."
        ),
        "signature": "All normalized ratios cluster near 1.00; hold, write, and read stability checks pass.",
    },
    1: {
        "title": "Class 1 · Resistive Open Fault",
        "target": "Series resistance on access path M5 (BL–Q) or M6 (BLB–Qb)",
        "sweep": "R_open ∈ {200 Ω, 500 Ω, 1 kΩ, 2 kΩ, 5 kΩ, 10 kΩ}",
        "physics": (
            "Added series contact/via resistance throttles bitline charge/discharge current during write "
            "and read-strobe windows, sharply inflating write delay (t_write) and collapsing bitline swing (ΔV_BL)."
        ),
        "signature": "t_write_norm surges (>1.3x to >100x); dv_bl_norm drops; read SNM stays high or rises slightly.",
    },
    2: {
        "title": "Class 2 · Bridging Fault (Q–Qb Shunt)",
        "target": "Resistive shunt R_bridge between storage nodes Q and Qb",
        "sweep": "R_bridge ∈ {500 Ω, 1 kΩ, 2 kΩ, 5 kΩ, 10 kΩ}",
        "physics": (
            "A resistive defect directly bridges complementary nodes Q and Qb, creating a continuous "
            "VDD-to-GND crowbar leakage path in standby and fighting regenerative latch feedback."
        ),
        "signature": "iddq_norm rises by orders of magnitude; snm_hold_norm and snm_read_norm collapse.",
    },
    3: {
        "title": "Class 3 · Vth Drift (Storage Pair M1–M4)",
        "target": "Threshold voltage shift |ΔV_TO| on latch transistors M1–M4",
        "sweep": "|ΔV_TO| ∈ {+5%, +10%, +15%, +20%, +25%, +30%}",
        "physics": (
            "Bias-temperature aging elevates |V_TO| on latch pull-up (M1, M2) and pull-down (M3, M4) "
            "devices simultaneously, weakening regenerative inverter gain and reducing static noise margins."
        ),
        "signature": "snm_hold_norm and snm_read_norm degrade noticeably while write delay may slightly improve.",
    },
    4: {
        "title": "Class 4 · Vth Drift (Access Pair M5–M6)",
        "target": "Threshold voltage shift |ΔV_TO| on access NMOS M5 & M6",
        "sweep": "|ΔV_TO| ∈ {+5%, +10%, +15%, +20%, +25%, +30%}",
        "physics": (
            "Elevated access-NMOS threshold reduces pass-gate overdrive (V_WL − V_TH), throttling "
            "bitline write/read drive while isolating Q/Qb from read-disturb."
        ),
        "signature": "t_write_norm rises moderately, dv_bl_norm drops moderately, and snm_read_norm tends to increase.",
    },
}


def _pmos_left(
    x_bus: int,
    y_top: int,
    label: str,
    size: str,
    color: str,
    halo: bool = False,
) -> str:
    """Vertical PMOS on left rail (source top, drain bottom, gate facing right)."""
    y_bot = y_top + 44
    y_mid = (y_top + y_bot) // 2
    glow = (
        f'<rect x="{x_bus + 4}" y="{y_top - 4}" width="36" height="52" rx="6" '
        f'fill="{color}" fill-opacity="0.14" stroke="{color}" stroke-width="1.2" class="fault-pulse"/>'
        if halo
        else ""
    )
    return (
        f"{glow}"
        # Channel U-shape to x_bus + 14
        f'<polyline points="{x_bus},{y_top} {x_bus + 14},{y_top} {x_bus + 14},{y_bot} {x_bus},{y_bot}" '
        f'fill="none" stroke="{color}" stroke-width="2.1" stroke-linejoin="round"/>'
        # Gate oxide plate
        f'<line x1="{x_bus + 21}" y1="{y_top + 4}" x2="{x_bus + 21}" y2="{y_bot - 4}" stroke="{color}" stroke-width="2.4"/>'
        # PMOS inversion bubble + lead to gate bus (x_bus + 55)
        f'<circle cx="{x_bus + 27}" cy="{y_mid}" r="4.2" fill="#0B0F17" stroke="{color}" stroke-width="1.8"/>'
        f'<line x1="{x_bus + 31}" y1="{y_mid}" x2="{x_bus + 55}" y2="{y_mid}" stroke="{color}" stroke-width="1.8"/>'
        # Labels cleanly to the left
        f'<text x="{x_bus - 12}" y="{y_mid - 3}" text-anchor="end" fill="#E6EDF3" font-size="11.5" font-weight="700" font-family="IBM Plex Mono, monospace">{label}</text>'
        f'<text x="{x_bus - 12}" y="{y_mid + 11}" text-anchor="end" fill="#8B9AB2" font-size="9.5" font-family="IBM Plex Mono, monospace">{size}</text>'
    )


def _nmos_left(
    x_bus: int,
    y_top: int,
    label: str,
    size: str,
    color: str,
    halo: bool = False,
) -> str:
    """Vertical NMOS on left rail (drain top, source bottom, gate facing right)."""
    y_bot = y_top + 44
    y_mid = (y_top + y_bot) // 2
    glow = (
        f'<rect x="{x_bus + 4}" y="{y_top - 4}" width="32" height="52" rx="6" '
        f'fill="{color}" fill-opacity="0.14" stroke="{color}" stroke-width="1.2" class="fault-pulse"/>'
        if halo
        else ""
    )
    return (
        f"{glow}"
        f'<polyline points="{x_bus},{y_top} {x_bus + 14},{y_top} {x_bus + 14},{y_bot} {x_bus},{y_bot}" '
        f'fill="none" stroke="{color}" stroke-width="2.1" stroke-linejoin="round"/>'
        f'<line x1="{x_bus + 21}" y1="{y_top + 4}" x2="{x_bus + 21}" y2="{y_bot - 4}" stroke="{color}" stroke-width="2.4"/>'
        f'<line x1="{x_bus + 21}" y1="{y_mid}" x2="{x_bus + 55}" y2="{y_mid}" stroke="{color}" stroke-width="1.8"/>'
        f'<text x="{x_bus - 12}" y="{y_mid - 3}" text-anchor="end" fill="#E6EDF3" font-size="11.5" font-weight="700" font-family="IBM Plex Mono, monospace">{label}</text>'
        f'<text x="{x_bus - 12}" y="{y_mid + 11}" text-anchor="end" fill="#8B9AB2" font-size="9.5" font-family="IBM Plex Mono, monospace">{size}</text>'
    )


def _pmos_right(
    x_bus: int,
    y_top: int,
    label: str,
    size: str,
    color: str,
    halo: bool = False,
) -> str:
    """Vertical PMOS on right rail (source top, drain bottom, gate facing left)."""
    y_bot = y_top + 44
    y_mid = (y_top + y_bot) // 2
    glow = (
        f'<rect x="{x_bus - 40}" y="{y_top - 4}" width="36" height="52" rx="6" '
        f'fill="{color}" fill-opacity="0.14" stroke="{color}" stroke-width="1.2" class="fault-pulse"/>'
        if halo
        else ""
    )
    return (
        f"{glow}"
        f'<polyline points="{x_bus},{y_top} {x_bus - 14},{y_top} {x_bus - 14},{y_bot} {x_bus},{y_bot}" '
        f'fill="none" stroke="{color}" stroke-width="2.1" stroke-linejoin="round"/>'
        f'<line x1="{x_bus - 21}" y1="{y_top + 4}" x2="{x_bus - 21}" y2="{y_bot - 4}" stroke="{color}" stroke-width="2.4"/>'
        f'<circle cx="{x_bus - 27}" cy="{y_mid}" r="4.2" fill="#0B0F17" stroke="{color}" stroke-width="1.8"/>'
        f'<line x1="{x_bus - 31}" y1="{y_mid}" x2="{x_bus - 55}" y2="{y_mid}" stroke="{color}" stroke-width="1.8"/>'
        f'<text x="{x_bus + 12}" y="{y_mid - 3}" text-anchor="start" fill="#E6EDF3" font-size="11.5" font-weight="700" font-family="IBM Plex Mono, monospace">{label}</text>'
        f'<text x="{x_bus + 12}" y="{y_mid + 11}" text-anchor="start" fill="#8B9AB2" font-size="9.5" font-family="IBM Plex Mono, monospace">{size}</text>'
    )


def _nmos_right(
    x_bus: int,
    y_top: int,
    label: str,
    size: str,
    color: str,
    halo: bool = False,
) -> str:
    """Vertical NMOS on right rail (drain top, source bottom, gate facing left)."""
    y_bot = y_top + 44
    y_mid = (y_top + y_bot) // 2
    glow = (
        f'<rect x="{x_bus - 36}" y="{y_top - 4}" width="32" height="52" rx="6" '
        f'fill="{color}" fill-opacity="0.14" stroke="{color}" stroke-width="1.2" class="fault-pulse"/>'
        if halo
        else ""
    )
    return (
        f"{glow}"
        f'<polyline points="{x_bus},{y_top} {x_bus - 14},{y_top} {x_bus - 14},{y_bot} {x_bus},{y_bot}" '
        f'fill="none" stroke="{color}" stroke-width="2.1" stroke-linejoin="round"/>'
        f'<line x1="{x_bus - 21}" y1="{y_top + 4}" x2="{x_bus - 21}" y2="{y_bot - 4}" stroke="{color}" stroke-width="2.4"/>'
        f'<line x1="{x_bus - 21}" y1="{y_mid}" x2="{x_bus - 55}" y2="{y_mid}" stroke="{color}" stroke-width="1.8"/>'
        f'<text x="{x_bus + 12}" y="{y_mid - 3}" text-anchor="start" fill="#E6EDF3" font-size="11.5" font-weight="700" font-family="IBM Plex Mono, monospace">{label}</text>'
        f'<text x="{x_bus + 12}" y="{y_mid + 11}" text-anchor="start" fill="#8B9AB2" font-size="9.5" font-family="IBM Plex Mono, monospace">{size}</text>'
    )


def _nmos_access(
    x_center: int,
    y_bus: int,
    y_wl: int,
    label: str,
    size: str,
    color: str,
    halo: bool = False,
) -> str:
    """Horizontal NMOS pass-gate (channel above y_bus, gate lead up to y_wl)."""
    x_l, x_r = x_center - 24, x_center + 24
    glow = (
        f'<rect x="{x_center - 30}" y="{y_bus - 34}" width="60" height="38" rx="6" '
        f'fill="{color}" fill-opacity="0.14" stroke="{color}" stroke-width="1.2" class="fault-pulse"/>'
        if halo
        else ""
    )
    return (
        f"{glow}"
        f'<polyline points="{x_l},{y_bus} {x_l},{y_bus - 15} {x_r},{y_bus - 15} {x_r},{y_bus}" '
        f'fill="none" stroke="{color}" stroke-width="2.1" stroke-linejoin="round"/>'
        f'<line x1="{x_l + 3}" y1="{y_bus - 22}" x2="{x_r - 3}" y2="{y_bus - 22}" stroke="{color}" stroke-width="2.4"/>'
        # Gate tap to Wordline WL
        f'<line x1="{x_center}" y1="{y_bus - 22}" x2="{x_center}" y2="{y_wl}" stroke="#818CF8" stroke-width="1.6"/>'
        f'<circle cx="{x_center}" cy="{y_wl}" r="3.2" fill="#818CF8"/>'
        # Clean label below pass gate
        f'<text x="{x_center}" y="{y_bus + 18}" text-anchor="middle" fill="#E6EDF3" font-size="11.5" font-weight="700" font-family="IBM Plex Mono, monospace">{label}</text>'
        f'<text x="{x_center}" y="{y_bus + 31}" text-anchor="middle" fill="#8B9AB2" font-size="9.5" font-family="IBM Plex Mono, monospace">{size}</text>'
    )


def _gnd_symbol(cx: int, y_top: int) -> str:
    return (
        f'<line x1="{cx - 12}" y1="{y_top}" x2="{cx + 12}" y2="{y_top}" stroke="#64748B" stroke-width="2"/>'
        f'<line x1="{cx - 8}" y1="{y_top + 5}" x2="{cx + 8}" y2="{y_top + 5}" stroke="#64748B" stroke-width="1.8"/>'
        f'<line x1="{cx - 4}" y1="{y_top + 10}" x2="{cx + 4}" y2="{y_top + 10}" stroke="#64748B" stroke-width="1.5"/>'
    )


def render_sram_schematic_svg(fault_class: int) -> str:
    """Return a clean IEEE-style animated SVG schematic for the selected fault class."""
    c_wire = "#64748B"
    c_cyan = "#38BDF8"
    c_emerald = "#10B981"
    c_amber = "#F59E0B"
    c_rose = "#F43F5E"
    c_violet = "#A78BFA"
    c_dim = "#94A3B8"

    # Per-group highlighting
    if fault_class == 0:
        c_lat, c_acc = c_emerald, c_cyan
        halo_lat, halo_acc = False, False
    elif fault_class == 1:
        c_lat, c_acc = c_dim, c_amber
        halo_lat, halo_acc = False, True
    elif fault_class == 2:
        c_lat, c_acc = c_rose, c_dim
        halo_lat, halo_acc = False, False
    elif fault_class == 3:
        c_lat, c_acc = c_cyan, c_dim
        halo_lat, halo_acc = True, False
    else:
        c_lat, c_acc = c_dim, c_violet
        halo_lat, halo_acc = False, True

    # Left bitline wire to M5 (leave gap if R_open is inserted on M5 path)
    if fault_class == 1:
        bl_to_m5 = (
            f'<line x1="58" y1="210" x2="78" y2="210" stroke="{c_amber}" stroke-width="2"/>'
            f'<line x1="130" y1="210" x2="156" y2="210" stroke="{c_amber}" stroke-width="2"/>'
            # IEEE zigzag resistor R_open cleanly in series
            f'<polyline points="78,210 83,202 91,218 99,202 107,218 115,202 123,218 130,210" '
            f'fill="none" stroke="#FBBF24" stroke-width="2.2" stroke-linejoin="round"/>'
            f'<text x="104" y="192" text-anchor="middle" fill="#FBBF24" font-size="10.5" font-weight="600" font-family="IBM Plex Mono, monospace">R_open</text>'
            # Animated throttled pulse along M5 path
            f'<path d="M 58 210 L 270 210" class="flow-slow" fill="none" stroke="#FBBF24" stroke-width="2" stroke-dasharray="5 6" opacity="0.8"/>'
        )
    else:
        bl_to_m5 = f'<line x1="58" y1="210" x2="156" y2="210" stroke="{c_wire}" stroke-width="2"/>'

    # Center fault overlay / badge
    if fault_class == 0:
        center_overlay = (
            '<path d="M 270 90 L 270 330" class="flow-healthy" fill="none" stroke="#10B981" stroke-width="2" stroke-dasharray="5 7" opacity="0.45"/>'
            '<path d="M 510 90 L 510 330" class="flow-healthy" fill="none" stroke="#10B981" stroke-width="2" stroke-dasharray="5 7" opacity="0.45"/>'
            '<rect x="295" y="384" width="190" height="24" rx="5" fill="#0D2821" stroke="#10B981" stroke-width="1"/>'
            '<text x="390" y="400" text-anchor="middle" fill="#34D399" font-size="10.5" font-weight="600" font-family="IBM Plex Mono, monospace">NOMINAL BISTABLE LATCH</text>'
        )
    elif fault_class == 1:
        center_overlay = (
            '<text x="676" y="196" text-anchor="middle" fill="#8B9AB2" font-size="9.5" font-family="IBM Plex Mono, monospace">(or on M6)</text>'
            '<rect x="275" y="384" width="230" height="24" rx="5" fill="#2A1C07" stroke="#F59E0B" stroke-width="1"/>'
            '<text x="390" y="400" text-anchor="middle" fill="#FBBF24" font-size="10.5" font-weight="600" font-family="IBM Plex Mono, monospace">ACCESS PATH OPEN · t_write ↑</text>'
        )
    elif fault_class == 2:
        center_overlay = (
            # Clean bridge between Q (270, 210) and Qb (510, 210), avoiding gate buses at 325 & 455 with hops
            '<line x1="270" y1="210" x2="318" y2="210" stroke="#F43F5E" stroke-width="2.1"/>'
            '<path d="M 318 210 A 7 7 0 0 1 332 210" fill="none" stroke="#F43F5E" stroke-width="2.1"/>'
            '<line x1="332" y1="210" x2="356" y2="210" stroke="#F43F5E" stroke-width="2.1"/>'
            '<polyline points="356,210 362,201 370,219 378,201 386,219 394,201 402,219 410,201 418,219 424,210" '
            'fill="none" stroke="#FB7185" stroke-width="2.3" stroke-linejoin="round" class="fault-pulse"/>'
            '<line x1="424" y1="210" x2="448" y2="210" stroke="#F43F5E" stroke-width="2.1"/>'
            '<path d="M 448 210 A 7 7 0 0 1 462 210" fill="none" stroke="#F43F5E" stroke-width="2.1"/>'
            '<line x1="462" y1="210" x2="510" y2="210" stroke="#F43F5E" stroke-width="2.1"/>'
            '<path d="M 270 210 L 510 210" class="flow-fault" fill="none" stroke="#FDA4AF" stroke-width="1.8" stroke-dasharray="6 5" opacity="0.75"/>'
            '<text x="390" y="195" text-anchor="middle" fill="#FB7185" font-size="10.5" font-weight="700" font-family="IBM Plex Mono, monospace">R_bridge</text>'
            '<rect x="272" y="384" width="236" height="24" rx="5" fill="#2D0C16" stroke="#F43F5E" stroke-width="1"/>'
            '<text x="390" y="400" text-anchor="middle" fill="#FDA4AF" font-size="10.5" font-weight="600" font-family="IBM Plex Mono, monospace">SHUNT LEAKAGE · I_DDQ ↑↑ · SNM ↓</text>'
        )
    elif fault_class == 3:
        center_overlay = (
            '<rect x="260" y="384" width="260" height="24" rx="5" fill="#0B2436" stroke="#38BDF8" stroke-width="1"/>'
            '<text x="390" y="400" text-anchor="middle" fill="#7DD3FC" font-size="10.5" font-weight="600" font-family="IBM Plex Mono, monospace">|ΔV_TO| +5%..+30% ON M1–M4 · SNM ↓</text>'
        )
    else:
        center_overlay = (
            '<rect x="260" y="384" width="260" height="24" rx="5" fill="#1E1638" stroke="#A78BFA" stroke-width="1"/>'
            '<text x="390" y="400" text-anchor="middle" fill="#C4B5FD" font-size="10.5" font-weight="600" font-family="IBM Plex Mono, monospace">|ΔV_TO| +5%..+30% ON M5–M6 · ΔV_BL ↓</text>'
        )

    raw_svg = f"""
    <div style="background:#0B101B; border:1px solid #243044; border-radius:10px; padding:12px 14px;">
      <svg viewBox="0 0 780 420" width="100%" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="180nm 6T SRAM IEEE Schematic">
        <defs>
          <style>
            .flow-healthy {{ animation: dashMove 1.8s linear infinite; }}
            .flow-slow {{ animation: dashMove 1.4s linear infinite; }}
            .flow-fault {{ animation: dashMove 0.75s linear infinite; }}
            .fault-pulse {{ animation: pulseStroke 1.6s ease-in-out infinite; }}
            @keyframes dashMove {{
              to {{ stroke-dashoffset: -24; }}
            }}
            @keyframes pulseStroke {{
              0%, 100% {{ opacity: 1; }}
              50% {{ opacity: 0.45; }}
            }}
          </style>
        </defs>

        <!-- VDD Rail -->
        <line x1="230" y1="42" x2="550" y2="42" stroke="#38BDF8" stroke-width="2.2" stroke-opacity="0.75"/>
        <text x="390" y="25" text-anchor="middle" fill="#38BDF8" font-size="11.5" font-weight="700" font-family="IBM Plex Mono, monospace">VDD (0.9 V / 1.0 V / 1.1 V)</text>
        <circle cx="270" cy="42" r="3.2" fill="#38BDF8"/>
        <circle cx="510" cy="42" r="3.2" fill="#38BDF8"/>

        <!-- Wordline WL -->
        <line x1="95" y1="78" x2="685" y2="78" stroke="#818CF8" stroke-width="1.8" stroke-dasharray="5 3"/>
        <text x="390" y="68" text-anchor="middle" fill="#A5B4FC" font-size="11" font-weight="600" font-family="IBM Plex Mono, monospace">WL (Wordline)</text>

        <!-- Bitlines BL and BLB -->
        <line x1="58" y1="54" x2="58" y2="352" stroke="#CBD5E1" stroke-width="2.4"/>
        <text x="58" y="39" text-anchor="middle" fill="#E6EDF3" font-size="12" font-weight="700" font-family="IBM Plex Mono, monospace">BL</text>
        <circle cx="58" cy="210" r="3.5" fill="#CBD5E1"/>

        <line x1="722" y1="54" x2="722" y2="352" stroke="#CBD5E1" stroke-width="2.4"/>
        <text x="722" y="39" text-anchor="middle" fill="#E6EDF3" font-size="12" font-weight="700" font-family="IBM Plex Mono, monospace">BLB</text>
        <circle cx="722" cy="210" r="3.5" fill="#CBD5E1"/>

        <!-- Left Inverter Drain/Source Spine (x=270) -->
        <line x1="270" y1="42" x2="270" y2="108" stroke="{c_wire}" stroke-width="2"/>
        <line x1="270" y1="152" x2="270" y2="268" stroke="{c_wire}" stroke-width="2"/>
        <line x1="270" y1="312" x2="270" y2="352" stroke="{c_wire}" stroke-width="2"/>
        {_gnd_symbol(270, 352)}

        <!-- Right Inverter Drain/Source Spine (x=510) -->
        <line x1="510" y1="42" x2="510" y2="108" stroke="{c_wire}" stroke-width="2"/>
        <line x1="510" y1="152" x2="510" y2="268" stroke="{c_wire}" stroke-width="2"/>
        <line x1="510" y1="312" x2="510" y2="352" stroke="{c_wire}" stroke-width="2"/>
        {_gnd_symbol(510, 352)}

        <!-- Inverter Gate Buses (x=325 for M2/M3; x=455 for M1/M4) -->
        <line x1="325" y1="130" x2="325" y2="290" stroke="{c_wire}" stroke-width="1.8"/>
        <line x1="455" y1="130" x2="455" y2="290" stroke="{c_wire}" stroke-width="1.8"/>

        <!-- Cross-Coupling Wire 1: Q (270,180) -> M1/M4 Gate Bus (455,180) with bridge hop over x=325 -->
        <line x1="270" y1="180" x2="318" y2="180" stroke="{c_wire}" stroke-width="1.8"/>
        <path d="M 318 180 A 7 7 0 0 1 332 180" fill="none" stroke="{c_wire}" stroke-width="1.8"/>
        <line x1="332" y1="180" x2="455" y2="180" stroke="{c_wire}" stroke-width="1.8"/>
        <circle cx="270" cy="180" r="3.2" fill="#38BDF8"/>
        <circle cx="455" cy="180" r="3.2" fill="#94A3B8"/>

        <!-- Cross-Coupling Wire 2: Qb (510,240) -> M2/M3 Gate Bus (325,240) with bridge hop over x=455 -->
        <line x1="510" y1="240" x2="462" y2="240" stroke="{c_wire}" stroke-width="1.8"/>
        <path d="M 462 240 A 7 7 0 0 0 448 240" fill="none" stroke="{c_wire}" stroke-width="1.8"/>
        <line x1="448" y1="240" x2="325" y2="240" stroke="{c_wire}" stroke-width="1.8"/>
        <circle cx="510" cy="240" r="3.2" fill="#38BDF8"/>
        <circle cx="325" cy="240" r="3.2" fill="#94A3B8"/>

        <!-- Access Path Wires -->
        {bl_to_m5}
        <line x1="204" y1="210" x2="270" y2="210" stroke="{c_wire}" stroke-width="2"/>
        <line x1="510" y1="210" x2="576" y2="210" stroke="{c_wire}" stroke-width="2"/>
        <line x1="624" y1="210" x2="722" y2="210" stroke="{c_wire}" stroke-width="2"/>

        <!-- MOSFET Symbols (M1-M6) -->
        {_pmos_left(270, 108, "M2 PMOS", "360/180nm", c_lat, halo_lat)}
        {_nmos_left(270, 268, "M3 NMOS", "720/180nm", c_lat, halo_lat)}
        {_pmos_right(510, 108, "M1 PMOS", "360/180nm", c_lat, halo_lat)}
        {_nmos_right(510, 268, "M4 NMOS", "720/180nm", c_lat, halo_lat)}
        {_nmos_access(180, 210, 78, "M5", "540/180nm", c_acc, halo_acc)}
        {_nmos_access(600, 210, 78, "M6", "540/180nm", c_acc, halo_acc)}

        <!-- Storage Nodes Q and Qb -->
        <circle cx="270" cy="210" r="5.5" fill="#0B0F17" stroke="#38BDF8" stroke-width="2.2"/>
        <text x="256" y="200" text-anchor="end" fill="#E6EDF3" font-size="13" font-weight="700" font-family="IBM Plex Mono, monospace">Q</text>

        <circle cx="510" cy="210" r="5.5" fill="#0B0F17" stroke="#38BDF8" stroke-width="2.2"/>
        <text x="524" y="200" text-anchor="start" fill="#E6EDF3" font-size="13" font-weight="700" font-family="IBM Plex Mono, monospace">Qb</text>

        <!-- Parasitic Node Capacitances C_Q and C_Qb -->
        <line x1="270" y1="330" x2="236" y2="330" stroke="#475569" stroke-width="1.4"/>
        <line x1="224" y1="322" x2="224" y2="338" stroke="#64748B" stroke-width="1.8"/>
        <line x1="236" y1="322" x2="236" y2="338" stroke="#64748B" stroke-width="1.8"/>
        <line x1="224" y1="330" x2="206" y2="330" stroke="#475569" stroke-width="1.4"/>
        <line x1="206" y1="330" x2="206" y2="352" stroke="#475569" stroke-width="1.4"/>
        {_gnd_symbol(206, 352)}
        <text x="230" y="352" text-anchor="middle" fill="#64748B" font-size="9.5" font-family="IBM Plex Mono, monospace">C_Q 1fF</text>

        <line x1="510" y1="330" x2="544" y2="330" stroke="#475569" stroke-width="1.4"/>
        <line x1="544" y1="322" x2="544" y2="338" stroke="#64748B" stroke-width="1.8"/>
        <line x1="556" y1="322" x2="556" y2="338" stroke="#64748B" stroke-width="1.8"/>
        <line x1="556" y1="330" x2="574" y2="330" stroke="#475569" stroke-width="1.4"/>
        <line x1="574" y1="330" x2="574" y2="352" stroke="#475569" stroke-width="1.4"/>
        {_gnd_symbol(574, 352)}
        <text x="548" y="352" text-anchor="middle" fill="#64748B" font-size="9.5" font-family="IBM Plex Mono, monospace">C_Qb 1fF</text>

        <!-- Dynamic Fault Overlay -->
        {center_overlay}
      </svg>
    </div>
    """
    return "\n".join(line.strip() for line in raw_svg.splitlines() if line.strip())
