function k_mul_result = k_mul(a, b, C)
    % Multiplies two hypercomplex scalars a, b in K = R^d using C (d x d x d)
    a = a(:); b = b(:);
    d = length(a);
    k_mul_result = zeros(d, 1);
    for k = 1:d
        k_mul_result(k) = a.' * C(:, :, k) * b;
    end
end
