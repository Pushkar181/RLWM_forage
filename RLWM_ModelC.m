function [sim_data] = RLWM_M(theta, expe_data, M)
rng(42);
    %% Extract model parameters
    alpha = theta(M.thetamapping(1));   % RL learning rate
    stick = theta(M.thetamapping(2));   % Choice stickiness
    rho = theta(M.thetamapping(3));   % WM weight (rho)
    forget = theta(M.thetamapping(4));  % WM decay
    epsilon = theta(M.thetamapping(5)); % Lapse rate
    beta = theta(M.thetamapping(6)) ;   % Inverse temperature
    K = theta(M.thetamapping(7)) ;   % WM capacity

    %% Set up
    sim_data = expe_data;
    blocks = unique(expe_data(:,3)); % block numbers
    nA = 1; % Assume always one action per row (you adapt this for multi-choice)

    for bl = blocks'
        idx = find(expe_data(:,3) == bl); % trials in this block

        actions = expe_data(idx, 1) + 1;         % observed choices (1-indexed)
        rewards = expe_data(idx, 4)/200;             % rewards
        ns = expe_data(idx(1), 15);              % number of options (patches)
        patch_rewards = expe_data(idx, 5:5+ns-1)/200;% reward matrix

       
        A = ns;
        q_init = 1/A * ones(1, A);  % flat initialization

        Q = q_init; % RL values
        WM = q_init; % WM values
        prev_action = zeros(1, A);

        for t = 1:length(idx)
            s = 1;

            % Decay WM values
            WM = WM + forget * (q_init - WM);

            % Capacity-based WM weight
            w = rho * min(1.0, K / A);

            % Combine RL and WM values with stickiness
            rl_values = Q(s,:) + stick * prev_action;
            wm_values = WM(s,:) + stick * prev_action;

            % Softmax for RL
            rl_temp = beta * (rl_values - max(rl_values));
            rl_probs = exp(rl_temp);
            rl_probs = rl_probs / sum(rl_probs);

            % Softmax for WM
            wm_temp = beta * (wm_values - max(wm_values));
            wm_probs = exp(wm_temp);
            wm_probs = wm_probs / sum(wm_probs);

            % Combine with mixture and lapse
            action_probs = w * wm_probs + (1 - w) * rl_probs;
            action_probs = epsilon/A + (1 - epsilon) * action_probs;
            action_probs = action_probs / sum(action_probs);

            % Simulate action
            if t == 1
                a = actions(1); % use actual for first step
            else
                a = select(action_probs);
            end
            sim_data(idx(t), 1) = a - 1; % zero-indexed output

            % Get reward
            r = patch_rewards(t, a);

            % Update RL
            Q(s,a) = Q(s,a) + alpha * (r - Q(s,a));

            % Update WM (learning rate = 1)
            WM(s,a) = WM(s,a) + 1.0 * (r - WM(s,a));

            % Update stickiness
            prev_action = zeros(1, A);
            prev_action(a) = 1;
        end
    end
end

function a = select(pr)
    a = find(rand <= cumsum(pr), 1, 'first');
end
runGenRec = true; % Set true to run the simulation
if runGenRec
    clear all;

    % Participants and blocks to run
    participants = 1:6;
    blocks = 1:5;

    for p = participants
        for b = 2:2 % Change this to 1:length(blocks) if you want all blocks

            % Load experimental dataset
            dataset_file = sprintf('lab%d_%d.xlsx', p, b);
            try
                X = readmatrix(dataset_file); % Assumes first column is choices
            catch
                warning('Dataset not found: %s', dataset_file);
                continue;
            end

            % Load fit results
            fit_file = sprintf('nFitRLWM_datasetLab%d_%d.mat', p, b);
            try
                load(fit_file, 'Ms', 'All_Params', 'All_fits');
            catch
                warning('Fit file not found: %s', fit_file);
                continue;
            end

            % Run RLWM simulation
            gen_m = 1; % Use the first model variant
            gen_params = All_Params{gen_m};
            M = Ms{gen_m};

            sim_data = RLWM_M(gen_params(1,:), X, M);
            simulated_choices = sim_data(:,1); % Simulated choices
            experimental_choices = X(:,1);     % Actual choices

            % Plot simulated vs experimental choices
            figure;
            hold on;
            plot(simulated_choices, 'o-', 'LineWidth', 1.5, 'MarkerSize', 8, 'DisplayName', 'Simulated Choices');
            plot(experimental_choices, 'x-', 'LineWidth', 1.5, 'MarkerSize', 8, 'DisplayName', 'Experimental Choices');
            
            valid_trials = ~isnan(simulated_choices) & ~isnan(experimental_choices);
            num_matches = sum(simulated_choices(valid_trials) == experimental_choices(valid_trials));
            match_percent = 100 * num_matches / sum(valid_trials);

            % Display percentage
            fprintf('Participant %d, Block %d - Matching Choices: %.2f%%\n', p, b, match_percent);

            % Annotate on the plot
            annotation_text = sprintf('Matching: %.2f%%', match_percent);
            text(1, max([simulated_choices; experimental_choices]) + 0.5, annotation_text, 'FontSize', 12, 'FontWeight', 'bold');
            title(sprintf('Choices vs Trials - Participant %d, Block %d', p, b));
            xlabel('Trial Number');
            ylabel('Choice');
            ylim([0, max([simulated_choices; experimental_choices]) + 1]);
            legend('show');
            grid on;
            hold off;
        end
    end
end
