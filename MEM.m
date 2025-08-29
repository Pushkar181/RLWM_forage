function [sim_data] = MEMmod(theta,expe_data,M)
rng(80)
alpha = theta(M.thetamapping(1));
betal = theta(M.thetamapping(2));
phil = theta(M.thetamapping(3));
betas = theta(M.thetamapping(4));
phis = theta(M.thetamapping(5));
si = theta(M.thetamapping(6));
del= theta(M.thetamapping(7));
gamma = theta(M.thetamapping(8));

Allblocks = expe_data(:,3); %currentBlock
AllReward = expe_data(:,4); %reward obtained in action
AllPatch = expe_data(:,15); %total patches
AllwPat = expe_data(:,1); %selected patch

% create new simulation data
sim_data = expe_data;

% identify number of blocks 
blocks = unique(Allblocks)';

% number of actions
nA = 1;
for bl = blocks
    
    Tb = find(Allblocks == bl);
    choices = AllwPat(Tb);
    ns = AllPatch(Tb);
    ns=ns(1);
    Allpatchrew = expe_data(Tb,5:5+ns-1);
    Q = zeros(1,ns);
    cnt = zeros(1,ns);
    L = 70*ones(1,ns);
    S = 70*ones(1,ns);
    P = zeros(1,ns);
    rewards = AllReward(Tb);
    for k = 2:length(choices)
        %s = stimuli(k-1);S
        if k<3
            % make first choice same as participants
            choice = choices(k-1)+1;
            r = rewards(k-1);
        else
            % make a choice
            
            choice = select(P);

            % store choice
            choices(k-1) = choice-1;
            rewards(k-1) = Allpatchrew(k-2,choice);
            r = Allpatchrew(k-2,choice);
            
        end
        cnt(1,choice) = 1 + cnt(1,choice);
        if r == 0
            Q(1,choice) = 0;
        else 
            Q(1,choice) = ((cnt(1,choice) * Q(1,choice)) + (alpha*r))/(cnt(1,choice)+alpha);
        end
        for i = 1:ns
            L(1,i) = L(1,i) + betal*fl(choice, i)*(Q(1,i)-L(1,i))-phil*L(1,i);
            S(1,i) = S(1,i) + betas*fl(choice, i)*(Q(1,i)-L(1,i))-phis*S(1,i);
        end
        M = L + si*S;
        for i = 1:ns
            if cnt (1,i)==0
                Z = M+del;
            else 
                Z = M;
            end
        end
        for i = 1:ns
            P(1,i) = exp(gamma*Z(1,i))/sum(exp(gamma*Z));
        end
        P = P / sum(P);
    end
    Allrewards(Tb) = rewards;
    Allchoices(Tb) = choices;
    sim_data(Tb,4)=rewards;
    sim_data(Tb,1)=choices;
end

end

function a = select(pr)
    % % Implement random choice selection based on a probability distribution
     a = find([0 cumsum(pr)] < rand, 1, 'last');
     % Select the index of the value with the highest probability
     % [~, a] = max(pr);
end
function  s = fl(choice, i)
    if (abs(choice-i) == 0)
        s=1;
    elseif (abs(choice-i) == 1 || abs(choice-i) == 7)
        s = 1/2;
    elseif (abs(choice-i) == 2 || abs(choice-i) == 8)
        s = 1/2.902;   
    elseif (abs(choice-i) == 3 || abs(choice-i) == 7)
        s = 1/3.618;
    elseif (abs(choice-i) == 4 || abs(choice-i) == 6)
        s = 1/4.078;
    elseif (abs(choice-i) == 5)
        s = 1/4.236;
    end
end


runModel = true; % Set to true to run the model
if runModel
    clear all;
    
    % Parameters
    participants = 6:6;
    blocks = 2; % Only focusing on block 2 as in your original script
    
    % Process each participant for block 2
    for p = participants
        % Load dataset
        dataset_file = sprintf('lab%d_%d.xlsx', p, blocks);
        try
            X = readmatrix(dataset_file);
        catch
            fprintf('Dataset not found: %s, skipping...\n', dataset_file);
            continue;
        end
        
        % Load model parameters (adjust as needed for your MEM model)
        fit_file = sprintf('modFitMEM_datasetLab%d_%d.mat', p, blocks);
        try
            load(fit_file, 'Ms', 'All_Params', 'All_fits');
            gen_params = All_Params{1}; % Assuming using the first set of parameters
        catch
            fprintf('Fit file not found: %s, using default parameters\n', fit_file);
            % Define default parameters for MEM model if file not found
            gen_params = [0.5, 0.5, 0.1, 0.5, 0.1, 0.5, 0.5, 1.0]; % Example values
            Ms.thetamapping = 1:8; % Define parameter mapping
        end
        
        % Run the MEM model
        sim_data = MEMmod(gen_params(1,:), X, Ms{1});
        
        % Extract experimental and simulated choices
        experimental_choices = X(:, 1);
        simulated_choices = sim_data(:, 1);
        
        % Calculate choice accuracy
        n_matches = sum(simulated_choices == experimental_choices);
        accuracy_percent = (n_matches / length(experimental_choices)) * 100;
        
        fprintf('Subject %d, Block %d: Choice match accuracy = %.2f%%\n', p, blocks, accuracy_percent);
        
        % Plot simulated and experimental choices
        figure;
        hold on;
        plot(simulated_choices, 'o-', 'LineWidth', 1.5, 'MarkerSize', 8, 'DisplayName', 'Simulated Choices');
        plot(experimental_choices, 'x-', 'LineWidth', 1.5, 'MarkerSize', 8, 'DisplayName', 'Experimental Choices');
        
        title(sprintf('Subject %d, Block %d: Choice Comparison', p, blocks));
        xlabel('Trial Number');
        ylabel('Choice');
        ylim([0, max([simulated_choices; experimental_choices]) + 1]);
        legend('show');
        grid on;
        hold off;
        
        % Optional: Plot rewards comparison
        figure;
        hold on;
        plot(sim_data(:,4), 'o-', 'LineWidth', 1.5, 'MarkerSize', 8, 'DisplayName', 'Simulated Rewards');
        plot(X(:,4), 'x-', 'LineWidth', 1.5, 'MarkerSize', 8, 'DisplayName', 'Experimental Rewards');
        
        title(sprintf('Subject %d, Block %d: Reward Comparison', p, blocks));
        xlabel('Trial Number');
        ylabel('Reward');
        legend('show');
        grid on;
        hold off;
    end
end
