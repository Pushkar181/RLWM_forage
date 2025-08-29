function llh = newerRLWM(theta, expe_data, M)
rng(42);
    %% Define model parameters
    alpha = theta(M.thetamapping(1));       % RL learning rate
    stick = theta(M.thetamapping(6));       % Stickiness
    rho = theta(M.thetamapping(5));         % WM weight (capacity scaling)
    forget = theta(M.thetamapping(4));      % WM decay
    epsilon = theta(M.thetamapping(7));     % Lapse rate
    beta = theta(M.thetamapping(2));        % Inverse temperature (used for both WM and RL)
    K = theta(M.thetamapping(5));           % WM capacity

    alpha_WM = 1.0;
    
    %% Extract data
    Allblocks = expe_data(:, 3);       % currentBlock
    AllReward = expe_data(:, 4);       % reward
    AllPatch = expe_data(:, 15);       % total patches (set size)
    AllwPat = expe_data(:, 1);         % choices (0-indexed)

    blocks = unique(Allblocks);
    llh = 0;
    prev_action = [];

    for bl = blocks'
        idx = find(Allblocks == bl);
        choices = AllwPat(idx);
        rewards = AllReward(idx)/200;
        ns = AllPatch(idx(1));         % Set size for this block
        A = ns;

        % Initialize RL and WM values
        Q = ones(1, A) / A;
        WM = ones(1, A) / A;
        q_init = 1/A * ones(1, A);

        for t = 2:length(choices)
            s = 1;  % single state in this design
            a = choices(t) + 1;  % +1 to MATLAB index

            % WM decay
            WM = WM + forget * (q_init - WM);

            % Weight of WM (capacity dependent)
            w = rho * min(1.0, K / A);

            % Add stickiness
            if isempty(prev_action)
                stick_vec = zeros(1, A);
            else
                stick_vec = zeros(1, A);
                stick_vec(prev_action) = 1;
            end

            q_rl = Q + stick * stick_vec;
            q_wm = WM + stick * stick_vec;

            % Softmax with stabilization
            q_rl = q_rl - max(q_rl);
            q_wm = q_wm - max(q_wm);

            rl_probs = exp(beta * q_rl);
            rl_probs = rl_probs / sum(rl_probs);

            wm_probs = exp(beta * q_wm);
            wm_probs = wm_probs / sum(wm_probs);

            % Mixed policy
            action_probs = w * wm_probs + (1 - w) * rl_probs;

            % Lapse (epsilon-greedy)
            action_probs = epsilon / A + (1 - epsilon) * action_probs;

            % Log-likelihood update
            prob = action_probs(a);
            prob = max(prob, realmin);  % Avoid log(0)
            llh = llh + log(prob);

            % Update Q and WM values
            r = rewards(t);
            Q(a) = Q(a) + alpha * (r - Q(a));
            WM(a) = WM(a) + alpha_WM * (r - WM(a));

            % Update stickiness memory
            prev_action = a;
        end
    end

    % Negate LLH for minimization
    llh = -llh;
end
