addpath(fullfile(fileparts(mfilename('fullpath')), '..', 'src'));
%% Representation-Covariant Higher-Order Optimization: Live MATLAB Benchmark
% Reference Implementation for:
%   Yalincak, U. U. (2026). "Representation-Covariant Higher-Order Optimization
%   via Two-Sided Operator Transformations over K-Algebras Using Tensors."
%   Zenodo. https://doi.org/10.5281/ZENODO.24751051
%
% Step through each section (Ctrl+Enter) to test L_n optimizability across:
%   1. (1,3) Minkowski Spacetime System (Indefinite Lorentzian Signature)
%   2. Singing Contest in Complex Numbers C (Scalar Readout vs. Pareto Cone)
%   3. Rank-4 Riemannian Curvature Tensor R^rho_{sigma mu nu} (Antisymmetry & Tidal Min)

clear; clc;
fprintf('====================================================================\n');
fprintf('  K-ALGEBRA TWO-SIDED OPERATOR OPTIMIZATION SUITE (DOI: 24751051)\n');
fprintf('====================================================================\n\n');

%% 1. (1,3) SPACETIME SYSTEM (MINKOWSKI PROPER-TIME ACTION)
% Raw input x = [t (s); x1 (m); x2 (m); x3 (m)] -> heterogeneous physical units.
% Y_in strips units via B_in = diag(L0/c, L0, L0, L0) into dimensionless u.
% Core engine g(u) = (u^0)^2 - (u^1)^2 - (u^2)^2 - (u^3)^2.

fprintf('--- EXAMPLE 1: (1,3) MINKOWSKI SPACETIME SYSTEM ---\n');
c  = 2.99792458e8; % Speed of light [m/s]
L0 = 1.0;          % Characteristic length [m]
E0 = 1.0;          % Characteristic energy scale [J]

B_in_1  = diag([L0/c, L0, L0, L0]);
W_in_1  = eye(4);
Y_in_1  = B_in_1 / W_in_1;
Y_out_1 = E0 * 1.0;

eta    = diag([1, -1, -1, -1]); % (+,-,-,-) Lorentzian signature
g_st   = @(u) u.' * eta * u;
Dg_st  = @(u) (2 * eta * u).';          % 1x4 covector
D2g_st = reshape(2 * eta, [1, 4, 4]);   % 1x4x4 Hessian tensor

% Pushforward D^2 f_x = Y_out * (D^2 g_u * (Y_in^-1)^{\otimes 2})
D2f_st = pushforward_Dn(D2g_st, Y_in_1, Y_out_1, 2);

% Check 1A: Unconstrained L_2 Optimizability (Cone Positivity of D^2 g_u)
eig_D2g = eig(squeeze(D2g_st));
L2_unconstrained = all(eig_D2g >= -1e-10);
fprintf('Unconstrained D^2 g_u eigenvalues : [%g, %g, %g, %g]\n', eig_D2g);
fprintf('Verdict (Unconstrained L_2)       : %d (NOT optimizable: indefinite saddle)\n', L2_unconstrained);

% Check 1B: Causal-Cone Restricted L_1 & O(1) Lorentz Boost Invariance
x_ev      = [1e-8; 1.0; 0.5; 0.0];       % Timelike event: ct = 2.998 m > |x| = 1.118 m
u_ev      = Y_in_1 \ x_ev;
h_u       = [1.0; 0.3; 0.2; 0.1];        % Future-directed timelike variation (h^0 > |h|)
dir_deriv = Dg_st(u_ev) * h_u;
L1_causal = (dir_deriv >= -1e-10);

% O(1) Passive Lorentz Boost Swap (beta = 0.6 along x1)
beta           = 0.6;
gam            = 1 / sqrt(1 - beta^2);
Boost          = [gam, -gam*beta, 0, 0; -gam*beta, gam, 0, 0; 0, 0, 1, 0; 0, 0, 0, 1];
Y_in_1_boosted = Y_in_1 / Boost;
u_boosted      = Y_in_1_boosted \ x_ev;

fprintf('Timelike directional D^1 g_u[h]   : %.4f -> Causal L_1 = %d (OPTIMIZABLE)\n', dir_deriv, L1_causal);
fprintf('g(u) pre-boost vs. post-boost     : %.6f == %.6f (Exact Gauge Invariance)\n\n', g_st(u_ev), g_st(u_boosted));

%% 2. SINGING CONTEST IN COMPLEX NUMBERS (K = C, d = 2)
% Raw inputs x = [register_span (semitones); pitch_stability (1/cents); projection (dB)]
% Core g(u) in C: Re(g) = harmonic intonation lock, Im(g) = expressive vibrato phase.

fprintf('--- EXAMPLE 2: SINGING CONTEST IN COMPLEX NUMBERS (K = C) ---\n');
B_in_2 = diag([36.0, 100.0, 90.0]); % Unit scales: 3 octaves (36 st), 100 units, 90 dB
W_in_2 = diag([1.0, 1.2, 0.8]);     % Valuation weights: pitch stability prioritized 1.2x
Y_in_2 = B_in_2 / W_in_2;

u_star = [1.0; 1.0; 1.0];
g_sing = @(u) (1 - 0.5 * sum((u - u_star).^2)) * exp(1i * 0.4 * (u(1) - u(3)));

% Three vocal performances in raw physical coordinates
X_raw = [Y_in_2 * u_star, ...
         Y_in_2 * [1.15; 0.92; 0.70], ...
         Y_in_2 * [0.80; 0.85; 0.95]];
names = {'U_Peak', 'Aria_B', 'Tenor_C'};

% Judge Panel A: Classical Technical Judge (Y_out_A = 100, Scalar Readout rho = Re(z))
Y_out_A  = 100.0 + 0.0i;
f_old    = @(x) Y_out_A * g_sing(Y_in_2 \ x);
scores_A = arrayfun(@(k) f_old(X_raw(:, k)), 1:3);

% Check L_2 at U_Peak under Judge A (minimizing technical loss L = -Re(z))
H_tech     = complex_step_hessian(@(u) -real(Y_out_A * g_sing(u)), u_star);
eig_H      = eig(H_tech);
[~, idx_A] = max(real(scores_A));
L2_judgeA  = (idx_A == 1) && all(eig_H >= -1e-8);

% Judge Panel B: O(1) Passive Criteria Swap (rotates phase +pi/4, scales 120 pts)
% Zero re-evaluations of g_sing!
Y_out_B  = 120.0 * exp(1i * pi / 4);
T_out_AB = Y_out_B / Y_out_A;
f_new    = @(x) T_out_AB * f_old(x);
scores_B = arrayfun(@(k) f_new(X_raw(:, k)), 1:3);

% Cone (Pareto) Order on C = R^2: [Re(z); Im(z)] >=_C 0
V_cone    = [real(scores_B); imag(scores_B)];
is_pareto = false(1, 3);
for k = 1:3
    dom = all(V_cone >= V_cone(:, k) - 1e-10, 1) & any(V_cone > V_cone(:, k) + 1e-10, 1);
    is_pareto(k) = ~any(dom);
end

for k = 1:3
    fprintf('%-8s | Judge A: %6.2f + %5.2fi | Judge B: %6.2f + %5.2fi | Pareto: %d\n', ...
        names{k}, real(scores_A(k)), imag(scores_A(k)), real(scores_B(k)), imag(scores_B(k)), is_pareto(k));
end
fprintf('Judge A (Scalar Re) Winner        : %s | Loss Hessian eig = [%.1f, %.1f, %.1f] -> L_2 = %d (OPTIMIZABLE)\n', ...
    names{idx_A}, eig_H, L2_judgeA);
fprintf('Judge B (Cone Pareto) Frontier    : {%s} (No unique scalar max; frontier set optimal)\n\n', ...
    strjoin(names(is_pareto), ', '));

%% 3. LITERAL RANK-4 RIEMANNIAN CURVATURE TENSOR (R^rho_{sigma mu nu})
% Physical arc-length coordinates x = [s_theta (m); s_phi (m)] on a sphere of radius R0.
% Y_in = R0 * I_2 strips meters into dimensionless angles u = [theta; phi].
% Rank-4 transformation: R_phys = Y_out * (R_core * (Y_in^-1)^{\otimes 3}).

fprintf('--- EXAMPLE 3: LITERAL 4-INDEX RIEMANNIAN CURVATURE TENSOR ---\n');
R0      = 2.0; % Sphere radius [m]
Y_in_3  = R0 * eye(2);
Y_out_3 = Y_in_3; % Contravariant index transforms with Y_in

theta0 = pi / 3;
R_core = zeros(2, 2, 2, 2); % R^rho_{sigma mu nu} on unit sphere S^2
s2     = sin(theta0)^2;
R_core(1, 2, 1, 2) =  s2;
R_core(1, 2, 2, 1) = -s2;
R_core(2, 1, 1, 2) = -1.0;
R_core(2, 1, 2, 1) =  1.0;

% Pushforward rank-4 tensor via Proposition 1.2
R_phys = pushforward_Dn(R_core, Y_in_3, Y_out_3, 3);

% Check 3A: Raw Cone Positivity R^rho_{sigma mu nu} >= 0
raw_cone_pos = all(R_core(:) >= -1e-10);
K_core       = R_core(1, 2, 1, 2) / s2;
K_phys       = R_phys(1, 2, 1, 2) / s2;
fprintf('Raw Rank-4 Cone Positivity (R >= 0): %d (NOT optimizable: Riemann antisymmetry R_{abcd} = -R_{abdc})\n', raw_cone_pos);
fprintf('Sectional Curvature K_core vs K_phys: %.4f (dimensionless) -> %.4f [m^-2] (= 1/R0^2)\n', K_core, K_phys);

% Check 3B: Scalar Readout Optimization (Minimizing Tidal Curvature K(theta) on Oblate Spheroid)
eps_ob   = 0.2;
a_ax     = 1.0;
c_ax     = 1.0 - eps_ob;
K_oblate = @(th) (c_ax^2) / ((a_ax^2 * cos(th)^2 + c_ax^2 * sin(th)^2)^2);

th_pole  = 0.0; % Polar cap minimizes Gaussian curvature on an oblate spheroid (K = c^2/a^4 = 0.64)
dth      = 1e-6;
D1_K     = (K_oblate(th_pole + dth) - K_oblate(th_pole - dth)) / (2 * dth);
D2_K     = (K_oblate(th_pole + dth) - 2*K_oblate(th_pole) + K_oblate(th_pole - dth)) / (dth^2);
L2_tidal = (abs(D1_K) < 1e-6) && (D2_K >= -1e-10);

fprintf('Oblate Spheroid Pole (th = 0)      : K = %.4f, D^1 K = %.2e, D^2 K = %.4f -> L_2 = %d (OPTIMIZABLE)\n', ...
    K_oblate(th_pole), D1_K, D2_K, L2_tidal);

%% ========================================================================
%  LOCAL HELPER FUNCTIONS (Toolbox-Free Arbitrary-Rank Tensor Contractions)
%  ========================================================================
function Dnf = pushforward_Dn(Dng, Y_in, Y_out, n)
    % Implements Proposition 1.2: D^n f_x = Y_out o (D^n g_u o (Y_in^-1)^{\otimes n})
    Y_in_inv = inv(Y_in);
    T = Dng;
    for slot = 2:(n + 1)
        T = mode_n_product(T, Y_in_inv.', slot);
    end
    Dnf = mode_n_product(T, Y_out, 1);
end

function Y = mode_n_product(X, M, mode)
    % Contracts tensor X along 'mode' with matrix M (size: J x size(X, mode))
    sz = size(X);
    nd = ndims(X);
    if mode > length(sz), sz(end+1:mode) = 1; end
    perm   = [mode, 1:mode-1, mode+1:nd];
    X_perm = permute(X, perm);
    X_mat  = reshape(X_perm, sz(mode), []);
    Y_mat  = M * X_mat;
    sz_new = sz;
    sz_new(mode) = size(M, 1);
    Y_perm = reshape(Y_mat, sz_new(perm));
    Y      = ipermute(Y_perm, perm);
end

function H = complex_step_hessian(fun, u)
    % Second-order finite-difference Hessian for scalar readout functions
    d = length(u);
    H = zeros(d, d);
    h = 1e-5;
    for i = 1:d
        for j = i:d
            ei = zeros(d,1); ej = zeros(d,1);
            ei(i) = h; ej(j) = h;
            val = (fun(u + ei + ej) - fun(u + ei - ej) - fun(u - ei + ej) + fun(u - ei - ej)) / (4 * h^2);
            H(i,j) = val;
            H(j,i) = val;
        end
    end
end
