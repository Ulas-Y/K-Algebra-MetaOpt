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
