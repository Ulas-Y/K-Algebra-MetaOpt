function results = global_zmax_solver( ...
    algebraic_dimension, C, Weights_in, Weights_out, B_in, B_out, f_x, u_bounds, derivative_count, options)
% GLOBAL_ZMAX_SOLVER
% Global fiberwise z_u finder and L_n certification pipeline over K-algebras
% (Yalincak, 2026, DOI: 10.5281/ZENODO.24751051).
%
% Requires in path: compute_tensor_optimization.m, cayley_dickson_C.m, k_mul.m
%
% Inputs:
%   algebraic_dimension : d (1=R, 2=C, 4=H, 8=O, or custom d)
%   C                   : d x d x d structure tensor (pass [] to auto-build for d=1,2,4,8)
%   Weights_in, Weights_out, B_in, B_out : hypercomplex operator tensors (p x q x d)
%   f_x                 : function handle @(X_hyp) taking (m_x x d) -> (p_z x d)
%   u_bounds            : scalar R (sets [-R, R]^(m_u*d)) or (m_u*d x 2) [lb, ub] in core space U
%   derivative_count    : L_n certification order (typically n = 2)
%   options             : optional struct with fields:
%       .rho        - @(G_hyp) scalar readout handle to MAXIMIZE (omit/empty -> Pareto cone mode)
%       .n_qmc      - Halton quasi-random seed count (default: 96 * dim_u)
%       .pop_size   - DE population size (default: max(28, 8 * dim_u))
%       .max_gen    - DE generations per search (default: 55)
%       .n_weights  - Simplex weight count for Pareto sweep (default: 25)
%       .aug_eps    - Augmented Chebyshev tie-breaker weight (default: 1e-4)
%       .tol        - Numerical tolerance (default: 1e-5)

    if nargin < 10 || isempty(options), options = struct(); end
    d = algebraic_dimension;
    if isempty(C), C = cayley_dickson_C(d); end

    % --- STEP 1: Lift Operators & Parse Dimensionless Core Domain U ---
    B_in_op  = local_hyp_to_real_op(B_in, C, d);
    W_in_op  = local_hyp_to_real_op(Weights_in, C, d);
    B_out_op = local_hyp_to_real_op(B_out, C, d);
    W_out_op = local_hyp_to_real_op(Weights_out, C, d);

    Y_in_op  = B_in_op * local_apply_inv(W_in_op, eye(size(W_in_op, 1)));
    Y_out_op = B_out_op * W_out_op;

    dim_x = size(Y_in_op, 1);  m_x = dim_x / d;
    dim_u = size(Y_in_op, 2);  m_u = dim_u / d;
    dim_v = size(Y_out_op, 2); p_v = dim_v / d;
    dim_z = size(Y_out_op, 1); p_z = dim_z / d;

    if isscalar(u_bounds)
        lb = -abs(u_bounds) * ones(dim_u, 1);
        ub =  abs(u_bounds) * ones(dim_u, 1);
    else
        lb = u_bounds(:, 1);
        ub = u_bounds(:, 2);
    end

    % Default solver hyperparameters
    is_scalar = isfield(options, 'rho') && isa(options.rho, 'function_handle');
    n_qmc     = get_opt(options, 'n_qmc',     96 * dim_u);
    pop_size  = get_opt(options, 'pop_size',  max(28, 8 * dim_u));
    max_gen   = get_opt(options, 'max_gen',   55);
    n_weights = get_opt(options, 'n_weights', 25);
    aug_eps   = get_opt(options, 'aug_eps',   1e-4);
    tol       = get_opt(options, 'tol',       1e-5);

    % Dimensionless core evaluator: u_flat (dim_u x 1) -> g_flat (dim_v x 1)
    eval_g = @(uf) local_eval_g_flat(uf, f_x, Y_in_op, Y_out_op, m_x, d);

    % --- STEP 2: Halton Quasi-Monte Carlo Seeding in Normalized U-Space ---
    U_seeds = halton_box(n_qmc, lb, ub);
    G_seeds = zeros(dim_v, n_qmc);
    for k = 1:n_qmc
        G_seeds(:, k) = eval_g(U_seeds(:, k));
    end

    % Track componentwise utopia ceiling & nadir floor across evaluations
    z_utopia = max(G_seeds, [], 2);
    z_nadir  = min(G_seeds, [], 2);

    % --- STEP 3: Global Search (Scalar Readout vs. Chebyshev Pareto Sweep) ---
    if is_scalar
        rho = options.rho;
        scores_seed = zeros(1, n_qmc);
        for k = 1:n_qmc
            scores_seed(k) = rho(reshape(G_seeds(:, k), d, p_v).');
        end

        % Minimize negative scalar readout (-rho) to maximize rho(g(u))
        loss_fn = @(uf) -rho(reshape(eval_g(uf), d, p_v).');
        [~, order] = sort(scores_seed, 'descend');
        init_pop   = U_seeds(:, order(1:min(pop_size, n_qmc)));

        [pop_u, pop_loss] = run_de(loss_fn, lb, ub, init_pop, pop_size, max_gen);

        % Cluster top basin leaders and polish with bounded Nelder-Mead
        leaders_u = cluster_basins(pop_u, pop_loss, 0.05 * norm(ub - lb), 5);
        n_cand    = size(leaders_u, 2);
        cand_u    = zeros(dim_u, n_cand);
        nm_opts   = optimset('Display', 'off', 'MaxFunEvals', 350, 'MaxIter', 180, 'TolX', 1e-7, 'TolFun', 1e-7);

        for c_idx = 1:n_cand
            u_pol = fminsearch(@(u) bounded_penalty(u, loss_fn, lb, ub), leaders_u(:, c_idx), nm_opts);
            cand_u(:, c_idx) = min(max(u_pol, lb), ub);
        end

        % Certify each polished candidate via compute_tensor_optimization
        cert_list = repmat(struct('u', [], 'x', [], 'g_u', [], 'z_f', [], ...
                                  'rho_val', [], 'Is_Optimizable', 0, 'details', []), n_cand, 1);

        % Pass loss-sign readout at n=2 so positive-definite Hessian certifies a maximum
        if derivative_count == 2
            rho_oracle = @(G) -rho(G);
        else
            rho_oracle = rho;
        end

        for c_idx = 1:n_cand
            uf = cand_u(:, c_idx);
            xf = Y_in_op * uf;
            x_hyp = reshape(xf, d, m_x).';
            [g_hyp, is_opt, det] = compute_tensor_optimization( ...
                d, C, Weights_in, Weights_out, B_in, B_out, f_x, x_hyp, derivative_count, rho_oracle, [lb, ub]);
            zf = Y_out_op * reshape(g_hyp.', [], 1);

            cert_list(c_idx).u              = reshape(uf, d, m_u).';
            cert_list(c_idx).x              = x_hyp;
            cert_list(c_idx).g_u            = g_hyp;
            cert_list(c_idx).z_f            = reshape(zf, d, p_z).';
            cert_list(c_idx).rho_val        = rho(g_hyp);
            cert_list(c_idx).Is_Optimizable = is_opt;
            cert_list(c_idx).details        = det;
        end

        % Rank by highest scalar readout, prioritizing L_n-certified optima
        [~, best_order] = sort([cert_list.rho_val], 'descend');
        cert_list = cert_list(best_order);
        cert_idx  = find([cert_list.Is_Optimizable] == 1, 1, 'first');
        if isempty(cert_idx), cert_idx = 1; end

        results.mode       = 'scalar_readout';
        results.best       = cert_list(cert_idx);
        results.candidates = cert_list;
        results.Y_in_op    = Y_in_op;
        results.Y_out_op   = Y_out_op;
        results.transport  = @(Y_out_new) reshape(Y_out_new * reshape(cert_list(cert_idx).g_u.', [], 1), d, p_z).';

    else
        % --- CONE (PARETO) MODE: Augmented Chebyshev Simplex Sweep ---
        W_simplex = simplex_weights(dim_v, n_weights);
        n_w       = size(W_simplex, 2);
        cand_u    = zeros(dim_u, n_w);
        cand_g    = zeros(dim_v, n_w);
        nm_opts   = optimset('Display', 'off', 'MaxFunEvals', 280, 'MaxIter', 140, 'TolX', 1e-6, 'TolFun', 1e-6);

        for w_idx = 1:n_w
            lam = W_simplex(:, w_idx);
            scale_span = max(z_utopia - z_nadir, 1e-8);
            cheb_obj = @(uf) aug_chebyshev_loss(eval_g(uf), lam, z_utopia, scale_span, aug_eps);

            % Seed DE with best QMC points under current Chebyshev weight
            qmc_vals = zeros(1, n_qmc);
            for k = 1:n_qmc
                norm_reg = (z_utopia - G_seeds(:, k)) ./ scale_span;
                qmc_vals(k) = max(lam .* norm_reg) + aug_eps * sum(lam .* norm_reg);
            end
            [~, ord] = sort(qmc_vals, 'ascend');
            init_pop = U_seeds(:, ord(1:min(pop_size, n_qmc)));

            [pop_u, pop_val] = run_de(cheb_obj, lb, ub, init_pop, pop_size, max(25, round(max_gen * 0.6)));
            [~, best_i]      = min(pop_val);
            u_pol = fminsearch(@(u) bounded_penalty(u, cheb_obj, lb, ub), pop_u(:, best_i), nm_opts);
            u_pol = min(max(u_pol, lb), ub);
            g_pol = eval_g(u_pol);

            % Update utopia ceiling online if new component peak found
            z_utopia = max(z_utopia, g_pol);
            z_nadir  = min(z_nadir,  g_pol);

            cand_u(:, w_idx) = u_pol;
            cand_g(:, w_idx) = g_pol;
        end

        % Merge with QMC seeds and prune to strict non-dominated Pareto frontier
        all_u = [U_seeds, cand_u];
        all_g = [G_seeds, cand_g];
        [front_u, front_g] = pareto_prune(all_u, all_g, tol);

        n_front    = size(front_u, 2);
        front_list = repmat(struct('u', [], 'x', [], 'g_u', [], 'z_f', [], ...
                                   'Is_Optimizable', 0, 'details', []), n_front, 1);

        for f_idx = 1:n_front
            uf    = front_u(:, f_idx);
            xf    = Y_in_op * uf;
            x_hyp = reshape(xf, d, m_x).';
            [g_hyp, is_opt, det] = compute_tensor_optimization( ...
                d, C, Weights_in, Weights_out, B_in, B_out, f_x, x_hyp, derivative_count, [], [lb, ub]);
            zf = Y_out_op * reshape(g_hyp.', [], 1);

            front_list(f_idx).u              = reshape(uf, d, m_u).';
            front_list(f_idx).x              = x_hyp;
            front_list(f_idx).g_u            = g_hyp;
            front_list(f_idx).z_f            = reshape(zf, d, p_z).';
            front_list(f_idx).Is_Optimizable = is_opt;
            front_list(f_idx).details        = det;
        end

        results.mode            = 'pareto_cone';
        results.pareto_frontier = front_list;
        results.G_core_matrix   = front_g;
        results.Z_phys_matrix   = Y_out_op * front_g;
        results.z_utopia        = reshape(z_utopia, d, p_v).';
        results.Y_in_op         = Y_in_op;
        results.Y_out_op        = Y_out_op;
        results.transport       = @(Y_out_new) Y_out_new * front_g;
    end
end

%% ========================================================================
%  INTERNAL OPTIMIZATION & GEOMETRY HELPERS (100% Toolbox-Free)
%  ========================================================================
function val = aug_chebyshev_loss(g_vec, lam, z_utopia, scale_span, aug_eps)
    norm_regret = (z_utopia - g_vec) ./ scale_span;
    val = max(lam .* norm_regret) + aug_eps * sum(lam .* norm_regret);
end

function [front_u, front_g] = pareto_prune(U, G, tol)
    % Deduplicates near-identical points and keeps only non-dominated vectors
    N = size(G, 2);
    keep = true(1, N);
    for i = 1:N
        if ~keep(i), continue; end
        for j = (i+1):N
            if ~keep(j), continue; end
            if norm(G(:, i) - G(:, j)) <= tol
                keep(j) = false;
            end
        end
    end
    U = U(:, keep); G = G(:, keep);
    M = size(G, 2);
    is_nd = true(1, M);
    for i = 1:M
        dom = all(G >= G(:, i) - tol, 1) & any(G > G(:, i) + tol, 1);
        if any(dom), is_nd(i) = false; end
    end
    front_u = U(:, is_nd);
    front_g = G(:, is_nd);
end

function [pop, fit] = run_de(obj_fn, lb, ub, init_pop, pop_size, max_gen)
    % Classic DE/rand/1/bin global optimizer
    dim = length(lb);
    pop = init_pop;
    if size(pop, 2) < pop_size
        extra = lb + (ub - lb) .* rand(dim, pop_size - size(pop, 2));
        pop   = [pop, extra];
    end
    fit = zeros(1, pop_size);
    for i = 1:pop_size, fit(i) = obj_fn(pop(:, i)); end

    F = 0.7; CR = 0.85;
    for gen = 1:max_gen
        for i = 1:pop_size
            idx = randperm(pop_size, 3);
            mutant = pop(:, idx(1)) + F * (pop(:, idx(2)) - pop(:, idx(3)));
            mutant = min(max(mutant, lb), ub);

            cross = rand(dim, 1) < CR;
            cross(randi(dim)) = true;
            trial = pop(:, i);
            trial(cross) = mutant(cross);

            f_trial = obj_fn(trial);
            if f_trial <= fit(i)
                pop(:, i) = trial;
                fit(i)    = f_trial;
            end
        end
    end
end

function leaders = cluster_basins(pop, fit, radius, max_leaders)
    [~, ord] = sort(fit, 'ascend');
    pop = pop(:, ord);
    leaders = pop(:, 1);
    for i = 2:size(pop, 2)
        if size(leaders, 2) >= max_leaders, break; end
        dists = sqrt(sum((leaders - pop(:, i)).^2, 1));
        if all(dists > radius)
            leaders = [leaders, pop(:, i)]; %#ok<AGROW>
        end
    end
end

function val = bounded_penalty(u, obj_fn, lb, ub)
    u_c = min(max(u, lb), ub);
    val = obj_fn(u_c) + 1e4 * sum((u - u_c).^2);
end

function U = halton_box(n, lb, ub)
    dim = length(lb);
    p_list = primes(max(20, 15 * dim));
    U = zeros(dim, n);
    for j = 1:dim
        b = p_list(j);
        seq = zeros(1, n);
        for i = 1:n
            f = 1 / b; idx = i; val = 0;
            while idx > 0
                val = val + f * mod(idx, b);
                idx = floor(idx / b);
                f   = f / b;
            end
            seq(i) = val;
        end
        U(j, :) = lb(j) + (ub(j) - lb(j)) * seq;
    end
end

function W = simplex_weights(dim_v, n_weights)
    if dim_v == 1
        W = 1;
        return;
    end
    H = halton_box(n_weights, zeros(dim_v, 1), ones(dim_v, 1));
    H = max(-log(max(H, 1e-12)), 1e-6);
    W = [eye(dim_v), H ./ sum(H, 1)]; % Include exact axis corners + interior simplex
end

function g_flat = local_eval_g_flat(u_flat, f_x, Y_in_op, Y_out_op, m_x, d)
    x_flat = Y_in_op * u_flat;
    X_hyp  = reshape(x_flat, d, m_x).';
    Z_hyp  = f_x(X_hyp);
    z_flat = reshape(Z_hyp.', [], 1);
    g_flat = local_apply_inv(Y_out_op, z_flat);
end

function M_op = local_hyp_to_real_op(M_hyp, C, d)
    if d == 1 && ndims(M_hyp) == 2
        M_op = M_hyp;
        return;
    end
    [p, q, ~] = size(M_hyp);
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

function inverse = local_apply_inv(Y, v)
    if size(Y, 1) == size(Y, 2) && rcond(Y) > 1e-12
        inverse = Y \ v;
    else
        inverse = pinv(Y) * v;
    end
end

function v = get_opt(s, name, default)
    if isfield(s, name) && ~isempty(s.(name))
        v = s.(name);
    else
        v = default;
    end
end
