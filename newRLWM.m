function llh = newRLWM(theta,expe_data,M)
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


blocks = unique(Allblocks);

nA = 1;
llh = 0;

for bl = blocks
    Tb = find(Allblocks == bl);
    
    % Extract experiment information
    choices = AllwPat(Tb);
    rewards = AllReward(Tb)/200;
    ns = AllPatch(Tb);
    ns=ns(1);
    All_patch_rewards = expe_data(Tb,5:5+ns-1);
    mixture_weights = (agent_capacity)*ones(nA,ns);
    Q_WM = (1/ns)*ones(nA,ns);
    Q_RL = (1/ns)*ones(nA,ns);
    
    reward = 0;
    for k = 2:length(choices)
        R1 = choices(k-1)+1;
        choice = choices(k-1)+1;
        r = rewards(k-1);
        
        target = r - reward;
        Q_WM(1,R1) = Q_WM(1,R1)+ alpha_WM * (target-Q_WM(1,R1));
        
        q_temp = beta_WM * Q_WM;
        Act_sel_prb_WM = exp(q_temp) / sum(exp(q_temp));

        Act_sel_prb_WM = (Act_sel_prb_WM(1,:) * agent_capacity) + ((1 - agent_capacity) * 1/ns);
        Q_WM = Q_WM + (forget_degree * ((ones(1,ns)*(1/ns))-Q_WM));

        Q_RL(1,R1) = Q_RL(1,R1) + alpha_RL * (target-Q_RL(1,R1));
        q_temp = beta_RL * Q_RL;
        Act_sel_prb_RL = exp(q_temp) / sum(exp(q_temp));

        
        for i = 1:ns
            Action_Prob(1,i) = (1 - mixture_weights(1,i)) * Act_sel_prb_RL(1,i) + mixture_weights(1,i) * Act_sel_prb_WM(1,i);
        end


        Action_Prob(Action_Prob < 0) = 0;


        Action_Prob = Action_Prob/sum(Action_Prob(1,:));
        

        
        numerator = Act_sel_prb_WM(1,R1) * mixture_weights(1,R1);
        denominator = numerator + Act_sel_prb_RL(1,R1) * (1 - mixture_weights(1,R1)) ;
        mixture_weights(1,R1) = numerator / denominator;
        
        
        reward = r;
        lt = log(Action_Prob(AllwPat(k)+1));
        llh = llh + lt;
        
    end
    llh = -llh;
end

end