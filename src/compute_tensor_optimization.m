function [g_u, Is_Optimizable, details] = compute_tensor_optimization( ...
    algebraic_dimension, C, Weights_in, Weights_out, B_in, B_out, f_x, x_vector, derivative_count, rho, u_bounds)
% COMPUTE_TENSOR_OPTIMIZATION
% Hypercomplex K-algebra implementation (Yalincak, 2026, DOI: 10.5281/ZENODO.24751051).
%
% Inputs:
%   algebraic_dimension : d (1=R, 2=C, 4=H, 8=O, or arbitrary R^d algebra)
%   C                   : d x d x d structure-constant tensor (pass [] to auto-build for d=1,2,4,8)
%   Weights_in          : m x m x d (or m x m when d=1) hypercomplex valuation tensor
%   Weights_out         : p x p x d (or p x p when d=1) hypercomplex valuation tensor
%   B_in                : m_x x m x d dimensional basis tensor
%   B_out               : p_z x p x d dimensional basis tensor
%   f_x                 : function handle @(X_hyp) taking (m_x x d) -> (p_z x d)
%   x_vector            : m_x x d hypercomplex input matrix (each row is in K)
%   derivative_count    : optimization order n >= 0
%   rho                 : optional scalar readout handle @(G_hyp) -> real scalar (omit for Pareto cone mode)

    d   = algebraic_dimension;
    tol = 1e-6;

    if isempty(C)
        C = cayley_dickson_C(d);
    end

    % Normalize x_vector to (m_x x d)
    if d == 1 && size(x_vector, 2) ~= 1
        x_vector = x_vector(:);
    end
    m_x = size(x_vector, 1);

    % --- STEP 1: Lift Hypercomplex Tensors (p x q x d) -> Real K-Linear Operators ---
    B_in_op  = hyp_to_real_op(B_in, C, d);
    W_in_op  = hyp_to_real_op(Weights_in, C, d);
    B_out_op = hyp_to_real_op(B_out, C, d);
    W_out_op = hyp_to_real_op(Weights_out, C, d);

    % Y_in = B_in * W_in^{-1},  Y_out = B_out * W_out
    Y_in_op  = B_in_op * apply_inv(W_in_op, eye(size(W_in_op, 1)));
    Y_out_op = B_out_op * W_out_op;
    m_u      = size(Y_in_op, 2) / d;

    % --- STEP 2: Map Raw Input x (m_x x d) -> Dimensionless Core Input u (m_u x d) ---
    x_flat = reshape(x_vector.', [], 1);          % Stack each K-element contiguously: (m_x*d) x 1
    u_flat = apply_inv(Y_in_op, x_flat);
    u_hyp  = reshape(u_flat, d, m_u).';           % Back to (m_u x d) hypercomplex matrix

    % --- STEP 3: Extract Core Mapping g(u) from f(x) (Def. 1.1) ---
    if isa(f_x, 'function_handle')
        g_core_flat = @(uf) eval_core_flat(uf, f_x, Y_in_op, Y_out_op, m_x, d);
        g_flat      = g_core_flat(u_flat);
        p_v         = length(g_flat) / d;
        g_u         = reshape(g_flat, d, p_v).';  % Output as (p_v x d) hypercomplex matrix
    else
        z_flat = reshape(f_x.', [], 1);
        g_flat = apply_inv(Y_out_op, z_flat);
        p_v    = length(g_flat) / d;
        g_u    = reshape(g_flat, d, p_v).';
        if derivative_count >= 1
            error('Pass f_x as a function handle @(X_hyp)... when derivative_count >= 1.');
        end
    end

    % --- STEP 4: Compute D^{n-1} g_u and D^n g_u (Prop. 1.2) ---
    n = derivative_count;
    if n == 0
        Is_Optimizable = 1;
        details = struct('u', u_hyp, 'Y_in_op', Y_in_op, 'Y_out_op', Y_out_op, 'C', C);
        return;
    end

    Dn_minus_1 = frechet_Dn(g_core_flat, u_flat, n - 1);
    Dn         = frechet_Dn(g_core_flat, u_flat, n);

        % --- STEP 5: Verify L_n = 1 (Def. 1.3 & KKT Boundary Extension) ---
    use_scalar_readout = (nargin >= 10) && isa(rho, 'function_handle');
    dim_u_real = length(u_flat);

    has_bounds = (nargin >= 11) && ~isempty(u_bounds);
    if has_bounds && isscalar(u_bounds)
        u_bounds = [-abs(u_bounds) * ones(dim_u_real, 1), abs(u_bounds) * ones(dim_u_real, 1)];
    end
    pinned = false(dim_u_real, 1);

    % 5A: Opt_K(D^{n-1} g_u) == 1
    if n == 1
        delta     = 1e-4;
        pert_vals = zeros(length(g_flat), 2 * dim_u_real);
        for j = 1:dim_u_real
            ej = zeros(dim_u_real, 1); ej(j) = delta;
            u_plus  = u_flat + ej;
            u_minus = u_flat - ej;
            if has_bounds
                u_plus  = min(max(u_plus,  u_bounds(:, 1)), u_bounds(:, 2));
                u_minus = min(max(u_minus, u_bounds(:, 1)), u_bounds(:, 2));
            end
            pert_vals(:, 2*j - 1) = g_core_flat(u_plus);
            pert_vals(:, 2*j)     = g_core_flat(u_minus);
        end
        if use_scalar_readout
            scores = arrayfun(@(col) rho(reshape(pert_vals(:, col), d, p_v).'), 1:(2*dim_u_real));
            is_opt = rho(g_u) >= max(scores) - tol;
        else
            dom    = all(pert_vals >= g_flat - tol, 1) & any(pert_vals > g_flat + tol, 1);
            is_opt = ~any(dom);
        end
    else
        if use_scalar_readout
            grad_rho = frechet_Dn(@(uf) rho(reshape(g_core_flat(uf), d, p_v).'), u_flat, 1);
            g_vec    = grad_rho(:);
            if has_bounds
                % KKT complementary slackness for loss minimization:
                % Blocked descent at lb => g_vec > 0; blocked descent at ub => g_vec < 0
                at_lb  = (u_flat <= u_bounds(:, 1) + 1e-5) & (g_vec > 0);
                at_ub  = (u_flat >= u_bounds(:, 2) - 1e-5) & (g_vec < 0);
                pinned = at_lb | at_ub;
                g_vec(pinned) = 0;
            end
            rel_tol = max(1e-4, 1e-5 * abs(rho(g_u)));
            is_opt  = norm(g_vec) <= rel_tol;
        else
            is_opt = norm(Dn_minus_1(:)) <= tol;
        end
    end

    % 5B: Cone Positivity D^n g_u >=_K 0 (projected onto free coordinates at n = 2)
    if use_scalar_readout && n == 2
        H_rho  = squeeze(frechet_Dn(@(uf) rho(reshape(g_core_flat(uf), d, p_v).'), u_flat, 2));
        H_free = H_rho(~pinned, ~pinned);
        if isempty(H_free)
            is_pos = true; % All variables pinned at active KKT bounds
        else
            is_pos = all(eig(0.5 * (H_free + H_free.')) >= -tol);
        end
    else
        is_pos = all(Dn(:) >= -tol);
    end

    Is_Optimizable = double(is_opt && is_pos);
    details = struct('u', u_hyp, 'g_u', g_u, 'Dn_minus_1', Dn_minus_1, 'Dn', Dn, ...
                     'is_opt', is_opt, 'is_pos', is_pos, 'pinned', pinned, ...
                     'Y_in_op', Y_in_op, 'Y_out_op', Y_out_op);
end


%% ========================================================================
%  HYPERCOMPLEX ALGEBRA & OPERATOR HELPERS
%  ========================================================================
function k_mul_result = k_mul(a, b, C)
    % Multiplies two hypercomplex scalars a, b in K = R^d using C (d x d x d)
    a = a(:); b = b(:);
    d = length(a);
    k_mul_result = zeros(d, 1);
    for k = 1:d
        k_mul_result(k) = a.' * C(:, :, k) * b;
    end
end

function M_op = hyp_to_real_op(M_hyp, C, d)
    % Converts a hypercomplex matrix M_hyp (p x q x d) into its exact
    % (p*d) x (q*d) real K-linear left-multiplication block matrix.
    if d == 1 && ndims(M_hyp) == 2
        M_op = M_hyp;
        return;
    end
    [p, q, d_chk] = size(M_hyp);
    if d_chk ~= d
        error('Expected third dimension of operator tensor to equal algebraic_dimension d=%d.', d);
    end
    M_op = zeros(p * d, q * d);
    for i = 1:p
        for j = 1:q
            a   = reshape(M_hyp(i, j, :), d, 1);
            L_a = zeros(d, d);
            for k = 1:d
                L_a(k, :) = a.' * C(:, :, k);
            end
            M_op((i-1)*d + 1 : i*d, (j-1)*d + 1 : j*d) = L_a;
        end
    end
end

function g_flat = eval_core_flat(u_flat, f_x, Y_in_op, Y_out_op, m_x, d)
    x_flat = Y_in_op * u_flat;
    X_hyp  = reshape(x_flat, d, m_x).';
    Z_hyp  = f_x(X_hyp);
    z_flat = reshape(Z_hyp.', [], 1);
    g_flat = apply_inv(Y_out_op, z_flat);
end

function inverse = apply_inv(Y, v)
    % Exact linear solve for square invertible Y; Moore-Penrose pseudoinverse otherwise
    if size(Y, 1) == size(Y, 2) && rcond(Y) > 1e-12
        inverse = Y \ v;
    else
        inverse = pinv(Y) * v;
    end
end

function Dk = frechet_Dn(fun, u, order)
    % Recursive central-difference n-th Fréchet derivative tensor
    if order == 0
        Dk = fun(u);
        return;
    end
    dim = length(u);
    h   = 1e-5;
    D0  = frechet_Dn(fun, u, order - 1);
    sz  = size(D0);
    if order == 1 && sz(2) == 1, sz = sz(1); end
    Dk  = zeros([sz, dim]);
    idx = repmat({':'}, 1, length(sz));
    for j = 1:dim
        ej = zeros(dim, 1); ej(j) = h;
        D_plus  = frechet_Dn(fun, u + ej, order - 1);
        D_minus = frechet_Dn(fun, u - ej, order - 1);
        Dk(idx{:}, j) = (D_plus - D_minus) / (2 * h);
    end
end

function C = cayley_dickson_C(d)
    % Builds standard structure-constant tensor C (d x d x d) for d in {1, 2, 4, 8}
    C = zeros(d, d, d);
    C(1, 1, 1) = 1;
    if d == 1, return; end
    for idx = 2:d
        C(1, idx, idx) =  1;
        C(idx, 1, idx) =  1;
        C(idx, idx, 1) = -1;
    end
    if d == 2, return; end
    if d == 4
        triples = [2 3 4];
    elseif d == 8
        triples = [2 3 4; 2 5 6; 3 5 7; 4 5 8; 2 8 7; 3 6 8; 4 7 6];
    else
        error('Provide custom d x d x d tensor C when d is not 1, 2, 4, or 8.');
    end
    for t = 1:size(triples, 1)
        i = triples(t, 1); j = triples(t, 2); k = triples(t, 3);
        C(i, j, k) =  1; C(j, k, i) =  1; C(k, i, j) =  1;
        C(j, i, k) = -1; C(k, j, i) = -1; C(i, k, j) = -1;
    end
end
