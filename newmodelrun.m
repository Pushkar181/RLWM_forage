function [sim_data] = RLWM(theta,expe_data,M)
rng(42);
%% define model parameters
alpha = theta(M.thetamapping(1));%learning rate
beta_WM = theta(M.thetamapping(2));
beta_RL = theta(M.thetamapping(3));
forget_degree = theta(M.thetamapping(4));
agent_capacity = theta(M.thetamapping(5));
alpha_RL = alpha;
alpha_WM = 1;
%% set up the simulation experiment

% extract relevant experimental data
Allblocks = expe_data(:,3); %currentBlock
AllReward = expe_data(:,4); %reward obtained in action
AllPatch = expe_data(:,15); %total patches
AllwPat = expe_data(:,1); %selected patch

sim_data = expe_data;
blocks = unique(Allblocks);

nA = 1;

for bl = blocks
    Tb = find(Allblocks == bl);
    
    % Extract experiment information
    choices = AllwPat(Tb);
    rewards = AllReward(Tb)/200;
    
    ns = AllPatch(Tb);
    ns=ns(1);
    Allpatchrew = expe_data(Tb,5:5+ns-1)/200;
    mixture_weights = (agent_capacity)*ones(nA,ns);
    Q_WM = (1/ns)*ones(nA,ns);
    Q_RL = (1/ns)*ones(nA,ns);
    Action_Prob = 1/ns*ones(1,ns);
    reward = 0;
    for k = 2:length(choices)
        if k == 2
            R1 = choices(k-1)+1;
            choice = choices(k-1)-1;
            
            r = rewards(k-1);
        else
            R1 = select(Action_Prob);
            choice = R1-1;
            r = Allpatchrew(k-1,R1);
        end
        sim_data(k-1,1)=choice;
        target = r - reward;
        Q_WM(1,R1) = Q_WM(1,R1)+ alpha_WM * (target-Q_WM(1,R1));
        q_temp = beta_WM * Q_WM(1,:);
        
        Act_sel_prb_WM = exp(q_temp) / sum(exp(q_temp));
        Act_sel_prb_WM = (Act_sel_prb_WM(1,:) * agent_capacity) + ((1 - agent_capacity) * 1/ns)*ones(1,ns);
        Q_WM = Q_WM + (forget_degree * ((ones(1,ns)*(1/ns))-Q_WM));

        Q_RL(1,R1) = Q_RL(1,R1) + alpha_RL * ((target)-Q_RL(1,R1));

        q_temp = beta_RL * Q_RL(1,:);
        
        Act_sel_prb_RL = exp(q_temp) / sum(exp(q_temp));
        
        for i = 1:ns
            Action_Prob(1,i) = (1 - mixture_weights(1,i)) * Act_sel_prb_RL(1,i) + mixture_weights(1,i) * Act_sel_prb_WM(1,i);
        end


        Action_Prob(Action_Prob < 0) = 0;


        Action_Prob = Action_Prob/sum(Action_Prob(1,:));
        numerator = Act_sel_prb_WM(1,R1) * mixture_weights(1,R1);
        denominator = numerator + Act_sel_prb_RL(1,R1) * (1 - mixture_weights(1,R1));
        mixture_weights(1,R1) = numerator / denominator;
        reward = r;

    end
    
end
end
function a = select(pr)
    % % Implement random choice selection based on a probability distribution
    a = find([0 cumsum(pr)] < rand, 1, 'last');
     % Select the index of the value with the highest probability
    % [~, a] = max(pr);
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
            fit_file = sprintf('FitRLWM_datasetLab%d_%d.mat', p, b);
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

            sim_data = RLWM(gen_params(1,:), X, M);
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
