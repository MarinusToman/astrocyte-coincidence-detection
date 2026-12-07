"""Model parameters: geometry, initial conditions and kinetic constants.

Two presets are provided:

* ``CORRECTED`` (default): the model used for all results in the paper.
* ``AS_CODED``: reproduces the original MATLAB implementation, including
  three differences listed in docs/MODEL_CHANGES.md (the IP3R inactivation
  rate a2, the leaflet Ca2+ diffusion coefficient and IP3 being held at
  rest when ER release is switched off).

Both presets use the Nernst form of the branch boundary exchange (Eq. 4).
Setting ``branch.soma_exchange = "fick"`` selects the Fickian alternative,
used as a robustness check (conditions.main_fick_conditions and
conditions.boundary_ensemble_fick_conditions).

All other values are identical in the two presets. Units are SI unless
stated; concentrations are in M and volumes in L.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace


@dataclass(frozen=True)
class ExtracellularParams:
    """Synaptic cleft (ECS) and global extracellular space (GECS)."""
    Ca_e0: float = 1.5e-3       # M
    Na_e0: float = 135e-3       # M
    K_e0: float = 4e-3          # M
    Ca_gecs: float = 1.5e-3     # M, held fixed
    Na_gecs: float = 135e-3     # M, held fixed
    K_gecs: float = 4e-3        # M, held fixed
    vol_ecs: float = 2.6e-18    # L
    sa_ecs: float = 6e-15       # m^2
    g_ecs: float = 1.0          # S/m^2
    lam_ecs: float = 1.0        # conductance scaling factor


@dataclass(frozen=True)
class PresynapticParams:
    """Presynaptic terminal (Hodgkin-Huxley membrane, VGCC, PMCA)."""
    Ca0: float = 50e-9          # M
    Na0: float = 15e-3          # M
    K0: float = 130e-3          # M
    vol: float = (9.2363e-18) / 2  # L, terminal volume shared equally by pre and post
    sa: float = (1.3e-13) / 2      # m^2, terminal area shared equally by pre and post
    V_rest_mV: float = -70.0    # mV, HH reference potential
    C_uF_cm2: float = 1.0       # uF/cm^2
    g_Na_mS_cm2: float = 120.0  # mS/cm^2
    g_K_mS_cm2: float = 36.0    # mS/cm^2
    g_Leak_mS_cm2: float = 0.3  # mS/cm^2
    g_Ca_mS_cm2: float = 0.1    # mS/cm^2
    pmca_Vmax: float = 0.05e-6  # mol/(m^2 s)
    Tmax_glu: float = 1e-3      # M, maximum cleft glutamate
    Vp_glu: float = 2e-3        # V
    Kp_glu: float = 5e-3        # V


@dataclass(frozen=True)
class PostsynapticParams:
    """Postsynaptic terminal (AMPA, NMDA, NCX, leaks)."""
    Ca0: float = 50e-9          # M
    Na0: float = 15e-3          # M
    K0: float = 130e-3          # M
    C_F_m2: float = 0.01        # F/m^2
    g_AMPA: float = 0.18
    E_AMPA: float = 0.0         # V
    AMPA_alpha: float = 1.1e6   # 1/(M s)
    AMPA_beta: float = 190.0    # 1/s
    g_NMDA: float = 0.26
    E_NMDA: float = 0.0         # V
    NMDA_alpha: float = 7.2e4   # 1/(M s)
    NMDA_beta: float = 6.6      # 1/s
    Mg0: float = 2e-3           # M
    tau_v: float = 5e-3         # s, membrane decay constant


@dataclass(frozen=True)
class PscParams:
    """Perisynaptic cradle (PsC): membrane transport and geometry."""
    Ca0: float = 100e-9         # M
    Na0: float = 15e-3          # M
    K0: float = 130e-3          # M
    V_ast: float = -0.081       # V, astrocyte membrane potential
    vol: float = 8.2467e-18     # L
    sa: float = 1.1437e-13      # m^2
    eaat_Jmax: float = 300.0    # M/s per mM glutamate (Table S7).
    eaat_tau: float = 5e-3      # s
    ncx_Imax: float = 1.0       # A/m^2
    ncx_gamma: float = 0.35     # NCX energy partition
    nka_Kd_K: float = 0.0015    # M
    nka_Kd_Na: float = 0.010    # M
    nka_Imax: float = 0.13      # A/m^2
    kir_gMax: float = 10.0      # S/m^2


@dataclass(frozen=True)
class LeafletGeometry:
    """Leaflet connecting each cradle to the branch.

    D_Ca is 250 um^2/s in AS_CODED and 50 um^2/s in CORRECTED, an
    effective buffered value (Allbritton et al. 1992).
    """
    length: float = 10e-6                   # m
    cross_section_area: float = 3.1416e-16  # m^2 (20 nm diameter)
    D_Ca: float = 2.5e-10                   # m^2/s (AS_CODED value)
    D_IP3: float = 2.8e-10                  # m^2/s


@dataclass(frozen=True)
class BranchGeometry:
    """Astrocytic branch, modelled as a cylinder with a fixed boundary
    concentration at one end.

    Boundary Ca2+ exchange, selected by ``soma_exchange``:
      "nernst": J_s = gCa_soma * (-E_Ca) * A / (z F Vol), with E_Ca the
                Nernst potential between Ca_soma and branch Ca2+ (Eq. 4).
      "fick":   J_s = (D_Ca / length) * (Ca_soma - Ca) * A / Vol, the same
                form as the branch IP3 boundary exchange.
    IP3 boundary exchange always uses the Fickian form with D_IP3.
    """
    radius: float = 0.5e-6      # m
    length: float = 25e-6       # m
    Ca0: float = 100e-9         # M
    Na0: float = 15e-3          # M
    K0: float = 130e-3          # M
    Ca_soma: float = 100e-9     # M, fixed boundary concentration
    gCa_soma: float = 0.001     # A/(m^2 V), "nernst" form only
    soma_exchange: str = "nernst"
    D_Ca: float = 5e-11         # m^2/s, effective Ca2+ diffusion coefficient, "fick" form only
    D_IP3: float = 2.8e-10      # m^2/s, same value as along the leaflets


@dataclass(frozen=True)
class CicrParams:
    """ER Ca2+-induced Ca2+ release (Li and Rinzel 1994; De Pitta et al. 2009).

    All values follow De Pitta et al. (2009) except:

    * c0 = 2.68 uM (2 uM in De Pitta et al.). c0 sets the total Ca2+ pool
      relative to the resting concentration; 2.68 uM makes the resting
      state (Ca 100 nM, IP3 160 nM, h = 0.7338) a fixed point of the ER
      equations.
    * a2: 2e5 1/(M s) in CORRECTED. AS_CODED keeps the original 0.2e-6,
      a unit-conversion error that holds h at its initial value.
    """
    c1: float = 0.185            # ER/cytosol volume ratio
    r_c: float = 6.0             # 1/s, IP3R channel rate
    r_l: float = 0.11            # 1/s, ER leak rate
    v_er: float = 0.9e-6         # M/s, SERCA maximum rate
    k_er: float = 0.1e-6         # M, SERCA affinity
    d1: float = 0.13e-6          # M, IP3 dissociation
    d2: float = 1.049e-6         # M, Ca2+ inactivation dissociation
    d3: float = 0.9434e-6        # M, IP3 dissociation
    d5: float = 0.08234e-6       # M, Ca2+ activation dissociation
    c0: float = 2680e-9          # M, total Ca2+ relative to cytosolic volume
    a2: float = 0.2e-6           # 1/(M s), IP3R inactivation binding rate (AS_CODED value)
    h0: float = 0.7338           # initial IP3R gate value


@dataclass(frozen=True)
class Ip3Params:
    """IP3 production, degradation and diffusion.

    IP3 is produced in each cradle in proportion to cleft glutamate and
    diffuses to the branch along the leaflet. In addition, a fraction
    ``branch_glu_spillover_frac`` of the summed cradle glutamate drives IP3
    production at the branch directly. Degradation follows De Pitta et al.
    (2009): IP3 5-phosphatase and Ca2+-dependent IP3 3-kinase.
    """
    IP3_inf: float = 0.160e-6    # M, resting IP3
    tau_ip3: float = 7.0         # s, relaxation time to rest
    r_ip3: float = 7.2e-6        # M/s per mM glutamate
    r_5p: float = 0.05           # 1/s, 5-phosphatase rate
    v_3k: float = 2e-6           # M/s, 3-kinase maximum rate
    K_D: float = 0.7e-6          # M, 3-kinase Ca2+ affinity
    K_3: float = 1e-6            # M, 3-kinase IP3 affinity
    branch_glu_spillover_frac: float = 0.1  # fraction of summed cradle glutamate acting at the branch


@dataclass(frozen=True)
class ChannelFlags:
    """Switches for each current or pathway (1 = active, 0 = off)."""
    Ca_psc: int = 1
    Ca_pre: int = 1
    Ca_ecs: int = 1
    Ca_post: int = 1
    Na_psc: int = 1
    Na_ecs: int = 1
    K_psc: int = 1
    K_ecs: int = 1
    V_pre: int = 1
    V_post: int = 1
    INa_VG: int = 0
    INa_L_pre: int = 0
    IK_VG: int = 0
    IK_L_pre: int = 0
    INKA_pre: int = 0
    ICa_VG: int = 1
    ICa_L_pre: int = 1
    IPMCA_pre: int = 1
    INMDA: int = 1
    IAMPA: int = 1
    INKA_post: int = 0
    INa_L_post: int = 1
    IK_L_post: int = 0
    ICa_L_post: int = 1
    IPMCA_post: int = 0
    INCX_post: int = 1
    INKA_ast: int = 1
    INa_L_ast: int = 1
    IK_L_ast: int = 1
    ICa_L_ast: int = 0
    IEAAT: int = 1
    IKir: int = 1
    INCX: int = 1
    INa_proc: int = 0
    IK_proc: int = 0
    ICa_proc: int = 1       # leaflet-to-branch Ca2+ exchange
    ICa_soma: int = 1
    J_er: int = 1           # ER Ca2+ release and uptake
    INa_ecs: int = 1
    IK_ecs: int = 0
    ICa_ecs: int = 1
    IP3_diff_proc: int = 1       # leaflet-to-branch IP3 diffusion
    glu_spillover_proc: int = 1  # glutamate-driven IP3 production at the branch


@dataclass(frozen=True)
class Parameters:
    """All parameter groups plus the variant-specific ER-off behaviour."""
    ecs: ExtracellularParams = field(default_factory=ExtracellularParams)
    pre: PresynapticParams = field(default_factory=PresynapticParams)
    post: PostsynapticParams = field(default_factory=PostsynapticParams)
    psc: PscParams = field(default_factory=PscParams)
    leaflet: LeafletGeometry = field(default_factory=LeafletGeometry)
    branch: BranchGeometry = field(default_factory=BranchGeometry)
    cicr: CicrParams = field(default_factory=CicrParams)
    ip3: Ip3Params = field(default_factory=Ip3Params)
    flags: ChannelFlags = field(default_factory=ChannelFlags)

    # If True, IP3 is held at IP3_inf whenever flags.J_er == 0 (AS_CODED).
    freeze_ip3_when_er_off: bool = True

    variant: str = "as_coded"


AS_CODED = Parameters(variant="as_coded", freeze_ip3_when_er_off=True)

CORRECTED = Parameters(
    variant="corrected",
    freeze_ip3_when_er_off=False,
    leaflet=replace(LeafletGeometry(), D_Ca=5e-11),  # 50 um^2/s
    cicr=replace(CicrParams(), a2=2e5),
)


def get_variant(name: str) -> Parameters:
    name = name.lower()
    if name in ("as_coded", "as-coded", "original"):
        return AS_CODED
    if name in ("corrected", "fixed"):
        return CORRECTED
    raise ValueError(f"Unknown parameter variant {name!r}; expected 'as_coded' or 'corrected'")
