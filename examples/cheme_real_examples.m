function cheme_real_examples()
%% Real Chemical Engineering Benchmarks (d = 1 Real Algebra Collapse)
clear; clc;
d = 1;
C = cayley_dickson_C(d);

addpath(fullfile(fileparts(mfilename('fullpath')), '..', 'src'));
%% Real Chemical Engineering Benchmarks (d = 1 Real Algebra Collapse)
% Uses: global_zmax_solver.m, compute_tensor_optimization.m, cayley_dickson_C.m
clear; clc;
d = 1;
C = cayley_dickson_C(d);

fprintf('====================================================================\n');
fprintf('  REAL PROCESS ENGINEERING SUITE (d = 1 BLAS COLLAPSE)\n');
fprintf('====================================================================\n\n');

%% 1. REFINERY CRUDE OIL BLENDING (m_x = 3 streams -> p_z = 2 outputs)
% Raw X = [Q1_LightSweet; Q2_MediumSour; Q3_Reformate] in [m^3/hr]
% B_in = diag(120, 150, 80) [m^3/hr], W_in = diag(1.0, 1.2, 0.8)
% -> Y_in = B_in * W_in^-1 = diag(120, 125, 100) [m^3/hr] maps u in [0,1]^3 to Q_max!

fprintf('--- PROBLEM 1: REFINERY CRUDE OIL BLENDING ---\n');
B_in_1  = diag([120, 150, 80]);     % [m^3/hr] physical flow scales
W_in_1  = diag([1.0, 1.2, 0.8]);    % pump / supply availability weights
B_out_1 = diag([1000, 10]);         % Output 1: $1000/hr scale; Output 2: 10 kg_S/hr scale
W_out_1 = eye(2);

% Mode 1A: Scalar Readout (Net Operating Margin $/hr + $2.50/kg Sulfur Abatement Credit)
opts_crude.rho = @(G) G(1, 1) * 1000 + 2.5 * (G(2, 1) * 10);
res_crude = global_zmax_solver(d, C, W_in_1, W_out_1, B_in_1, B_out_1, @f_crude_blend, [0 1; 0 1; 0 1], 2, opts_crude);

Q_opt = res_crude.best.x;
Z_opt = res_crude.best.z_f;
Qtot  = sum(Q_opt);
ron   = (92*Q_opt(1) + 85*Q_opt(2) + 98*Q_opt(3)) / Qtot;
sul   = (0.25*Q_opt(1) + 1.80*Q_opt(2) + 0.05*Q_opt(3)) / Qtot;

fprintf('Optimal Blend [Q1, Q2, Q3] : [%.2f, %.2f, %.2f] m^3/hr (Total = %.2f m^3/hr)\n', Q_opt, Qtot);
fprintf('Product Specs              : RON = %.2f (min 91.0) | Sulfur = %.3f wt%% (max 0.50)\n', ron, sul);
fprintf('Net Margin & S-Abatement   : $%.2f/hr | %.2f kg S/hr | L_2 Certified = %d\n', ...
    Z_opt(1), Z_opt(2), res_crude.best.Is_Optimizable);

% Mode 1B: Cone (Pareto) Frontier + O(1) Passive Market/Regulation Shift
opts_pareto = struct('n_weights', 18);
res_pareto  = global_zmax_solver(d, C, W_in_1, W_out_1, B_in_1, B_out_1, @f_crude_blend, [0 1; 0 1; 0 1], 1, opts_pareto);

% Passive swap: Crack spread jumps 1.25x and sulfur credit triples (3.0x) -> ZERO calls to f_crude_blend!
Y_out_shock = diag([1250, 30]);
Z_shocked   = res_pareto.transport(Y_out_shock);
fprintf('Pareto Frontier Size       : %d blends | Post-Shock Max Margin = $%.2f/hr (0 core calls)\n\n', ...
    numel(res_pareto.pareto_frontier), max(Z_shocked(1, :)));

%% 2. PROCESS PIPE & CONTROL VALVE DIAMETER SIZING (m_x = 2 -> p_z = 1)
% Raw X = [D_pipe (m); C_v (US gpm / sqrt(psi))] -> Heterogeneous SI/Imperial units!
% B_in = diag(0.25 m, 300 Cv) normalizes both into dimensionless u in [0.3, 1.4]^2.

fprintf('--- PROBLEM 2: PIPE & CONTROL VALVE DIAMETER SIZING ---\n');
B_in_2  = diag([0.25, 300]);        % [m, US gpm/sqrt(psi)]
W_in_2  = eye(2);
B_out_2 = 1000;                     % [$1000/yr] cost scale
W_out_2 = 1;

% Minimize Total Annualized Cost ($/yr) -> Maximize -Cost via scalar readout rho
opts_valve.rho = @(G) -G(1, 1) * 1000;
res_valve = global_zmax_solver(d, C, W_in_2, W_out_2, B_in_2, B_out_2, @f_valve_sizing, [0.3 1.4; 0.3 1.4], 2, opts_valve);

Dp_opt   = res_valve.best.x(1);
Cv_opt   = res_valve.best.x(2);
cost_min = res_valve.best.z_f(1);

% Diagnostic hydraulics at certified optimum
[~, hyd] = f_valve_sizing(res_valve.best.x);
fprintf('Optimal Pipe ID D_p        : %.1f mm (%.4f m)\n', Dp_opt * 1000, Dp_opt);
fprintf('Optimal Valve Cv           : %.1f gpm/sqrt(psi)\n', Cv_opt);
fprintf('Hydraulics                 : v = %.2f m/s | Re = %.0f | dP_pipe = %.2f kPa | dP_valve = %.2f kPa (Auth = %.1f%%)\n', ...
    hyd.vel, hyd.Re, hyd.dP_pipe/1000, hyd.dP_valve/1000, hyd.auth * 100);
fprintf('Min Annualized Cost        : $%.2f/yr | L_2 Certified = %d\n', cost_min, res_valve.best.Is_Optimizable);

%% ========================================================================
%  PHYSICAL PROCESS MODELS
%  ========================================================================
function Z = f_crude_blend(X)
    Q1 = X(1, 1); Q2 = X(2, 1); Q3 = X(3, 1);
    Qtot = Q1 + Q2 + Q3 + 1e-9;

    % Linear volumetric RON & Sulfur blending + nonlinear off-spec penalties
    ron  = (92.0*Q1 + 85.0*Q2 + 98.0*Q3) / Qtot;
    sul  = (0.25*Q1 + 1.80*Q2 + 0.05*Q3) / Qtot;
    cost = 480.0*Q1 + 370.0*Q2 + 560.0*Q3;

    rev     = 590.0 * Qtot + 12.0 * max(0.0, ron - 90.0) * Qtot;
    pen_ron = 80.0 * max(0.0, 91.0 - ron)^2 * Qtot;
    pen_sul = 4500.0 * max(0.0, sul - 0.50)^2 * Qtot;
    pen_cap = 15.0 * max(0.0, Qtot - 260.0)^2; % CDU hydraulic ceiling = 260 m^3/hr

    margin  = rev - cost - pen_ron - pen_sul - pen_cap;
    s_saved = 850.0 * Qtot * (0.010 - sul / 100.0); % kg S avoided vs. 1.0 wt% baseline
    Z = [margin; s_saved];
end

function [Z, hyd] = f_valve_sizing(X)
    Dp    = X(1, 1);   % Pipe inner diameter [m]
    Cv    = X(2, 1);   % Control valve flow coefficient [US gpm / sqrt(psi)]
    Q     = 0.04;      % 40 L/s = 0.04 m^3/s
    rho_f = 860.0;     % kg/m^3
    mu_f  = 0.012;     % Pa*s
    L     = 250.0;     % m pipe length
    eps   = 4.5e-5;    % m commercial steel roughness

    vel     = Q / (0.25 * pi * Dp^2);
    Re      = rho_f * vel * Dp / mu_f;
    fD      = 0.25 / (log10((eps / Dp) / 3.7 + 5.74 / (Re^0.9)))^2;
    dP_pipe = fD * (L / Dp) * 0.5 * rho_f * vel^2;

    Q_gpm    = Q * 15850.323;
    SG       = rho_f / 1000.0;
    dP_valve = SG * (Q_gpm / Cv)^2 * 6894.757;
    dP_tot   = dP_pipe + dP_valve;

    % Annualized CapEx ($/yr) + Pump Electricity OpEx (8000 hr/yr, eta=0.72, $0.10/kWh)
    capex_yr = 18000.0 * (Dp^1.5) + 4.2 * (Cv^1.1);
    opex_yr  = ((Q * dP_tot) / 0.72 / 1000.0) * 8000.0 * 0.10;

    % Valve control authority >= 25% and minimum valve drop >= 35 kPa
    auth     = dP_valve / dP_tot;
    pen_auth = 5e5 * max(0.0, 0.25 - auth)^2;
    pen_dp   = 1e-4 * max(0.0, 35000.0 - dP_valve)^2;

    Z = capex_yr + opex_yr + pen_auth + pen_dp;
    if nargout > 1
        hyd = struct('vel', vel, 'Re', Re, 'dP_pipe', dP_pipe, 'dP_valve', dP_valve, 'auth', auth);
    end
end
end