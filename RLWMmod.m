function llh = RLWMmod(theta,K, expe_data, M,isrewarding,repl)
% This function performs one simulation of the model, and returns simulated
% data in the same format as experimental data
% input
% theta: vector of parameters (size depends on model M)
% expe_data: experimental data matrix that constrains the experiment on
% which the model is simulated (e.g. sequence of blocks, stimuli, correct
% actions, etc.)
% M: structure containing information about model to be simulated.
  
% rho = theta(M.thetamapping(3));
% g = theta(M.thetamapping(7));
% forget = theta(M.thetamapping(4));%WM decay

betawm =theta(M.thetamapping(5));
betarl = theta(M.thetamapping(6));
alpha = theta(M.thetamapping(1));%learning rate
stick = theta(M.thetamapping(2));% motor perseveration
rho = theta(M.thetamapping(3));
g = theta(M.thetamapping(7));
forget =theta(M.thetamapping(4));%WM decay

% model dependent parameters
% if M.pfixed(6)
%     biasWM = M.fixedvalue(6);% WM learning rate bias
% else
%     biasWM = theta(M.thetamapping(6));
% end
% % RL learning rate bias
% if M.pfixed(7)
%     biasRL = M.fixedvalue(7);
% else
%     biasRL = theta(M.thetamapping(7));
% end
% % RL r0 value (r0=1 --> H model)
% if M.pfixed(9)
%     r0 = M.fixedvalue(9);
% else
%     r0 = theta(M.thetamapping(9));
% end
% policy compression
% if length(M.pfixed)<10
%     chunk = 0;
% elseif M.pfixed(9)
%     chunk = M.fixedvalue(9);
% else
%     chunk = theta(M.thetamapping(9));
% end
chunk = 0;
% set up learning rates [alpha- alpha+]
alphaRL = [alpha alpha];
alphaWM = [1 0.5];
% if M.value==1
%     or = [r0,1];
% else
%     or = [1,1];
% 
% end

%% set up the simulation experiment

% extract relevant experimental data
Allblocks = expe_data(:,3); %currentBlock
AllReward = expe_data(:,4); %reward obtained in action
AllPatch = expe_data(:,15); %total patches
AllwPat = expe_data(:,1); %selected patch

currew = [];%creating array with rewards of patches for simulation
cont = 298.7;
for i = isrewarding
    if i==0
        currew(end+1)=0;
    else 
        currew(end+1)=70;
    end
end

% create new simulation data
sim_data = expe_data;

% identify number of blocks 
blocks = unique(Allblocks)';

% number of actions
nA = 1;
llh = 0;
w_values = [];
set_sizes = [];
%% start the simulation
% loop over blocks
for bl = blocks
    Tb = find(Allblocks == bl);
    % extract experiment information for current block
    choices = AllwPat(Tb);
    rewards = AllReward(Tb)/200;
    % rewards_raw = AllReward(Tb);
    % rewards = (rewards_raw - mean(rewards_raw)) / (std(rewards_raw) + 1e-6);
    ns = AllPatch(Tb);
    ns=ns(1);
    Allpatchrew = expe_data(Tb,5:5+ns-1)/200;
    % for n = 1:ns
    %     Allpatchrew(:,n) = (Allpatchrew(:,n)-mean(Allpatchrew(:,n)))/(std(Allpatchrew(:,n))+1e-6);
     % end
% for bl = blocks    
%     Tb = find(Allblocks == bl);
% 
%     % Extract experiment information
%     choices = AllwPat(Tb);
%     rewards_raw = AllReward(Tb);
% 
%     % PROPER 0-1 NORMALIZATION (Min-Max Scaling)
%     min_reward = min(rewards_raw);
%     max_reward = max(rewards_raw);
% 
%     % Handle case where all rewards are identical
%     if abs(max_reward - min_reward) < 1e-6
%         rewards = zeros(size(rewards_raw));  % All rewards become 0
%     else
%         rewards = (rewards_raw - min_reward) / (max_reward - min_reward);
%     end
% 
%     % For patch rewards (same principle)
%     ns = AllPatch(Tb);
%     ns = ns(1);
%     Allpatchrew = expe_data(Tb,5:5+ns-1);
% 
%     for n = 1:ns
%         patch_col = Allpatchrew(:,n);
%         col_min = min(patch_col);
%         col_max = max(patch_col);
% 
%         if abs(col_max - col_min) < 1e-6
%             Allpatchrew(:,n) = zeros(size(patch_col));
%         else
%             Allpatchrew(:,n) = (patch_col - col_min) / (col_max - col_min);
%         end
   
    % WM weight
    w = rho*min(1,K/ns);
    w_values = [w_values; w];
    set_sizes = [set_sizes; bl];
    if M.interact
        wint = w;
    else
        wint = 0;
    end
    
    % initialize RL/H weights, and WM weights.
    Q = (1/ns)*ones(nA,ns);
    
    WM = (1/ns)*ones(nA,ns);
    
   
    llh=0;
    reward=0;
    visited = 0*ones(1,ns);
    bRL = (1/ns)*ones(nA,ns);
    bWM = (1/ns)*ones(nA,ns);
    w = w*ones(nA, ns);
    cn=0;
    
    %loop over trials - 
    for k = 2:length(choices)
        %s = stimuli(k-1);
        R1 = choices(k-1)+1;
        choice = choices(k-1)+1;
        % reward is deterministic if choice corresponds to target choice
        % store reward
        r = rewards(k-1);
        p = r;
        r = r;
        if r==0
            visited(1,R1)=1;
        end
        % x = 0;
        % if r ~=0
        %     r=r+(g*2);
        % end
        % if r>1
        %     r=1;
        % end
        
        pwmc  = bWM;
        prl = bRL;
        
        % if w>0.99
        %     w=w/2;
        % end
        
        for i = 1:ns
            % if w(1,i) == 1
            %     w(1,i) = w(1,i)/2;
            % end
            w(1,i)=(pwmc(1,i)*w(1,i))/((pwmc(1,i)*w(1,i))+(prl(1,i)*(1-w(1,i)))+1e-3);
        end
        %wint=w;
        % model updates
        % WM decay
        
        
        
        % compute RL/H RPE
        % if r==0
        %     rpe = or(r+1)-(wint*WM(1,choice) + (1-wint)*Q(1,choice));
        % else 
        %     rpe = or(2)-(wint*WM(1,choice) + (1-wint)*Q(1,choice));
        % end
        % update RL/H
        if r==0
            Q(1,choice) = Q(1,choice) + alphaRL(r+1)*(r-Q(1,choice));
            Q(1,choice) = 0;

        else
           Q(1,choice)  = Q(1,choice) + alphaRL(2)*(r-Q(1,choice));
           
        end
        %update WM
        if r==0
            WM(1,choice) = WM(1,choice) + alphaWM(r+1)*(r-WM(1,choice));
            WM(1,choice)=0;
        else
            WM(1,choice) = WM(1,choice) + alphaWM(2)*(r-WM(1,choice));
            
        end
        
        % set up sticky choice
        side=zeros(1,ns);
        side(choice)=1;
        tem = g;
        if R1+1 == 9
            if Allpatchrew(k-1,1) == 0 && visited(1,1)==1
                g = 0;
            end
            Q(1,1) = Q(1,1) + g;
            WM(1,1) = WM(1,1) + g;
            g= tem;
            if Allpatchrew(k-1,R1 - 1) == 0 && visited(1,R1-1)==1
                g = 0;
            end
            WM(1, R1 - 1) = WM(1, R1 - 1) + g;
            Q(1, R1 - 1) = Q(1, R1- 1) + g;
            g =tem;

        elseif R1 - 1 == 0
            if Allpatchrew(k-1,8) == 0 && visited(1,8)==1
                g = 0;
            end
            WM(1,8) = WM(1,8) + g;
            Q(1,8) = Q(1,8) + g;
            g = tem;
            if Allpatchrew(k-1, R1 + 1) == 0 && visited(1,R1+1)==1
                g = 0;
            end
            WM(1, R1 + 1) = WM(1, R1 + 1) + g;
            Q(1, R1 + 1) = Q(1, R1 +1) + g;
            g=tem;

        else 
            if Allpatchrew(k-1,R1 - 1) == 0 && visited(1,R1 - 1)==1
                g = 0;
            end
            WM(1, R1 - 1) = WM(1, R1 - 1) + g;
            Q(1, R1 - 1) = Q(1, R1- 1) + g;
            g=tem;
            if Allpatchrew(k-1,R1 + 1) == 0 && visited(1,R1 + 1)==1
                g = 0;
            end
            WM(1, R1 + 1) = WM(1, R1 + 1) + g;
            Q(1, R1 + 1) = Q(1, R1 +1) + g;
            g=tem;
        end

        if R1+2 == 9
            if Allpatchrew(k-1,1) == 0 && visited(1,1)==1
                g = 0;
            end
            Q(1,1) = Q(1,1) + g/2;
            WM(1,1) = WM(1,1) + g/2;
            g= tem;
            if Allpatchrew(k-1,R1 - 2) == 0 && visited(1,R1 - 2)==1
                g = 0;
            end
            WM(1, R1 - 2) = WM(1, R1 - 2) + g/2;
            Q(1, R1 -2) = Q(1, R1-2) + g/2;
            g=tem;

        elseif R1 - 2 == 0
            if Allpatchrew(k-1,8) == 0 && visited(1,8)==1
                g = 0;
            end
            WM(1,8) = WM(1,8) + g/2;
            Q(1,8) = Q(1,8) + g/2;
            g=tem;
            if Allpatchrew(k-1,R1 + 2) == 0 && visited(1,R1 + 2)==1
                g = 0;
            end
            WM(1, R1 + 2) = WM(1, R1 + 2) + g/2;
            Q(1, R1 + 2) = Q(1, R1 +2) + g/2;
            g=tem;
        elseif R1+ 2 == 10
            if Allpatchrew(k-1,2) == 0 && visited(1,2)==1
                g = 0;
            end
            Q(1,2) = Q(1,2) + g/2;
            WM(1,2) = WM(1,2) + g/2;
            g=tem;
            if Allpatchrew(k-1,R1 - 2) == 0 && visited(1,R1 - 2)==1
                g = 0;
            end
            WM(1, R1 - 2) = WM(1, R1 - 2) + g/2;
            Q(1, R1 -2) = Q(1, R1-2) + g/2;
            g=tem;
        elseif R1 - 2 == -1
            if Allpatchrew(k-1,7) == 0 && visited(1,7)==1
                g = 0;
            end
            WM(1,7) = WM(1,7) +g/2;
            Q(1,7) = Q(1,7) + g/2;
            g=tem;
            if Allpatchrew(k-1,R1 + 2) == 0 && visited(1,R1+2)==1
                g = 0;
            end
            WM(1, R1 + 2) = WM(1, R1 + 2) + g/2;
            Q(1, R1 + 2) = Q(1, R1 +2) + g/2;
            g=tem;
        else 
            if Allpatchrew(k-1,R1- 2) == 0 && visited(1,R1-2)==1
                g = 0;
            end
            WM(1, R1 - 2) = WM(1, R1 - 2) + g/2;
            Q(1, R1 - 2) = Q(1, R1- 2) + g/2;
            g=tem;
            if Allpatchrew(k-1,R1 + 2) == 0 && visited(1,R1+2)==1
                g = 0;
            end
            WM(1, R1 + 2) = WM(1, R1 +2) + g/2;
            Q(1, R1 + 2) = Q(1, R1 +2) + g/2;
            g=tem;
        end

        if R1+3 == 9
            if Allpatchrew(k-1,1) == 0 && visited(1,1)==1
                g = 0;
            end
            Q(1,1) = Q(1,1) + g/4;
            WM(1,1) = WM(1,1) + g/4;
            g=tem;
            if Allpatchrew(k-1,R1 - 3) == 0 && visited(1,R1 - 3)==1
                g = 0;
            end
            WM(1, R1 - 3) = WM(1, R1 - 3) + g/4;
            Q(1, R1 -3) = Q(1, R1-3) + g/4;
            g=tem;
        elseif R1+3 == 10
            if Allpatchrew(k-1,2) == 0 && visited(1,2)==1
                g = 0;
            end
            Q(1,2) = Q(1,2) + g/4;
            WM(1,2) = WM(1,2) + g/4;
            g=tem;
            if Allpatchrew(k-1,R1 - 3) == 0 && visited(1,R1 - 3)==1
                g = 0;
            end
            WM(1, R1 - 3) = WM(1, R1 - 3) + g/4;
            Q(1, R1 -3) = Q(1, R1-3) + g/4;
            g=tem;
        elseif R1+3 == 11
            if Allpatchrew(k-1,3) == 0 && visited(1,3)==1
                g = 0;
            end
            Q(1,3) = Q(1,3) + g/4;
            WM(1,3) = WM(1,3) + g/4;
            g=tem;
            if Allpatchrew(k-1,R1 - 3) == 0 && visited(1,R1 - 3)==1
                g = 0;
            end
            WM(1, R1 - 3) = WM(1, R1 - 3) + g/4;
            Q(1, R1 -3) = Q(1, R1-3) + g/4;
            g=tem;
        elseif R1 - 3 == 0
            if Allpatchrew(k-1,8) == 0 && visited(1,8)==1
                g = 0;
            end
            WM(1,8) = WM(1,8) + g/4;
            Q(1,8) = Q(1,8) + g/4;
            g=tem;
            if Allpatchrew(k-1,R1 + 3) == 0 && visited(1,R1+3)==1
                g = 0;
            end
            WM(1, R1 + 3) = WM(1, R1 + 3) + g/4;
            Q(1, R1 + 3) = Q(1, R1 +3) + g/4;
            g=tem;
        elseif R1 - 3 == -1
            if Allpatchrew(k-1,7) == 0 && visited(1,7)==1
                g = 0;
            end
            WM(1,7) = WM(1,7) + g/4;
            Q(1,7) = Q(1,7) + g/4;
            g=tem;
            if Allpatchrew(k-1,R1 + 3) == 0 && visited(1,R1 + 3)==1
                g = 0;
            end
            WM(1, R1 + 3) = WM(1, R1 + 3) + g/4;
            Q(1, R1 + 3) = Q(1, R1 +3) + g/4;
            g=tem;
        elseif R1 - 3 == -2
            if Allpatchrew(k-1,6) == 0 && visited(1,6)==1
                g = 0;
            end
            WM(1,6) = WM(1,6) + g/4;
            Q(1,6) = Q(1,6) + g/4;
            g=tem;
            if Allpatchrew(k-1,R1 + 3) == 0 && visited(1,R1 + 3)==1
                g = 0;
            end
            WM(1, R1 + 3) = WM(1, R1 + 3) + g/4;
            Q(1, R1 + 3) = Q(1, R1 +3) + g/4;
            g=tem;
        else 
            if Allpatchrew(k-1,R1 - 3) == 0 && visited(1,R1 - 3)==1
                g = 0;
            end
            WM(1, R1 - 3) = WM(1, R1 - 3) + g/4;
            Q(1, R1 - 3) = Q(1, R1- 3) + g/4;
            g=tem;
            if Allpatchrew(k-1,R1 + 3) == 0 && visited(1,R1+3)==1
                g = 0;
            end
            WM(1, R1 + 3) = WM(1, R1 +3) + g/4;
            Q(1, R1 + 3) = Q(1, R1 +3) + g/4;
            g=tem;
        end
        
        % W = zeros(1,ns);
        % R = zeros(1,ns);
        % if R1+1 == 9
        %     if Allpatchrew(k-1,1) == 0 && visited(1,1)==1
        %         g = 0;
        %     end
        %     R(1,1) = R(1,1) + g;
        %     W(1,1) = W(1,1) + g;
        %     g= tem;
        %     if Allpatchrew(k-1,R1 - 1) == 0 && visited(1,R1-1)==1
        %         g = 0;
        %     end
        %     W(1, R1 - 1) = W(1, R1 - 1) + g;
        %     R(1, R1 - 1) = R(1, R1- 1) + g;
        %     g =tem;
        % 
        % elseif R1 - 1 == 0
        %     if Allpatchrew(k-1,8) == 0 && visited(1,8)==1
        %         g = 0;
        %     end
        %     W(1,8) = W(1,8) + g;
        %     R(1,8) = R(1,8) + g;
        %     g = tem;
        %     if Allpatchrew(k-1, R1 + 1) == 0 && visited(1,R1+1)==1
        %         g = 0;
        %     end
        %     W(1, R1 + 1) = W(1, R1 + 1) + g;
        %     R(1, R1 + 1) = R(1, R1 +1) + g;
        %     g=tem;
        % 
        % else 
        %     if Allpatchrew(k-1,R1 - 1) == 0 && visited(1,R1 - 1)==1
        %         g = 0;
        %     end
        %     W(1, R1 - 1) = W(1, R1 - 1) + g;
        %     R(1, R1 - 1) = R(1, R1- 1) + g;
        %     g=tem;
        %     if Allpatchrew(k-1,R1 + 1) == 0 && visited(1,R1 + 1)==1
        %         g = 0;
        %     end
        %     W(1, R1 + 1) = W(1, R1 + 1) + g;
        %     R(1, R1 + 1) = R(1, R1 +1) + g;
        %     g=tem;
        % end
        % 
        % if R1+2 == 9
        %     if Allpatchrew(k-1,1) == 0 && visited(1,1)==1
        %         g = 0;
        %     end
        %     R(1,1) = R(1,1) + g/2;
        %     W(1,1) = W(1,1) + g/2;
        %     g= tem;
        %     if Allpatchrew(k-1,R1 - 2) == 0 && visited(1,R1 - 2)==1
        %         g = 0;
        %     end
        %     W(1, R1 - 2) = W(1, R1 - 2) + g/2;
        %     R(1, R1 -2) = R(1, R1-2) + g/2;
        %     g=tem;
        % 
        % elseif R1 - 2 == 0
        %     if Allpatchrew(k-1,8) == 0 && visited(1,8)==1
        %         g = 0;
        %     end
        %     W(1,8) = W(1,8) + g/2;
        %     R(1,8) = R(1,8) + g/2;
        %     g=tem;
        %     if Allpatchrew(k-1,R1 + 2) == 0 && visited(1,R1 + 2)==1
        %         g = 0;
        %     end
        %     W(1, R1 + 2) = W(1, R1 + 2) + g/2;
        %     R(1, R1 + 2) = R(1, R1 +2) + g/2;
        %     g=tem;
        % elseif R1+ 2 == 10
        %     if Allpatchrew(k-1,2) == 0 && visited(1,2)==1
        %         g = 0;
        %     end
        %     R(1,2) = R(1,2) + g/2;
        %     W(1,2) = W(1,2) + g/2;
        %     g=tem;
        %     if Allpatchrew(k-1,R1 - 2) == 0 && visited(1,R1 - 2)==1
        %         g = 0;
        %     end
        %     W(1, R1 - 2) = W(1, R1 - 2) + g/2;
        %     R(1, R1 -2) = R(1, R1-2) + g/2;
        %     g=tem;
        % elseif R1 - 2 == -1
        %     if Allpatchrew(k-1,7) == 0 && visited(1,7)==1
        %         g = 0;
        %     end
        %     W(1,7) = W(1,7) + g/2;
        %     R(1,7) = R(1,7) + g/2;
        %     g=tem;
        %     if Allpatchrew(k-1,R1 + 2) == 0 && visited(1,R1+2)==1
        %         g = 0;
        %     end
        %     W(1, R1 + 2) = W(1, R1 + 2) + g/2;
        %     R(1, R1 + 2) = R(1, R1 +2) + g/2;
        %     g=tem;
        % else 
        %     if Allpatchrew(k-1,R1- 2) == 0 && visited(1,R1-2)==1
        %         g = 0;
        %     end
        %     W(1, R1 - 2) = W(1, R1 - 2) + g/2;
        %     R(1, R1 - 2) = R(1, R1- 2) + g/2;
        %     g=tem;
        %     if Allpatchrew(k-1,R1 + 2) == 0 && visited(1,R1+2)==1
        %         g = 0;
        %     end
        %     W(1, R1 + 2) = W(1, R1 +2) + g/2;
        %     R(1, R1 + 2) = R(1, R1 +2) + g/2;
        %     g=tem;
        % end
        % 
        % if R1+3 == 9
        %     if Allpatchrew(k-1,1) == 0 && visited(1,1)==1
        %         g = 0;
        %     end
        %     R(1,1) = R(1,1) + g/4;
        %     W(1,1) = W(1,1) + g/4;
        %     g=tem;
        %     if Allpatchrew(k-1,R1 - 3) == 0 && visited(1,R1 - 3)==1
        %         g = 0;
        %     end
        %     W(1, R1 - 3) = W(1, R1 - 3) + g/4;
        %     R(1, R1 -3) = R(1, R1-3) + g/4;
        %     g=tem;
        % elseif R1+3 == 10
        %     if Allpatchrew(k-1,2) == 0 && visited(1,2)==1
        %         g = 0;
        %     end
        %     R(1,2) = R(1,2) + g/4;
        %     W(1,2) = W(1,2) + g/4;
        %     g=tem;
        %     if Allpatchrew(k-1,R1 - 3) == 0 && visited(1,R1 - 3)==1
        %         g = 0;
        %     end
        %     W(1, R1 - 3) = W(1, R1 - 3) + g/4;
        %     R(1, R1 -3) = R(1, R1-3) + g/4;
        %     g=tem;
        % elseif R1+3 == 11
        %     if Allpatchrew(k-1,3) == 0 && visited(1,3)==1
        %         g = 0;
        %     end
        %     R(1,3) = R(1,3) + g/4;
        %     W(1,3) = W(1,3) + g/4;
        %     g=tem;
        %     if Allpatchrew(k-1,R1 - 3) == 0 && visited(1,R1 - 3)==1
        %         g = 0;
        %     end
        %     W(1, R1 - 3) = W(1, R1 - 3) + g/4;
        %     R(1, R1 -3) = R(1, R1-3) + g/4;
        %     g=tem;
        % elseif R1 - 3 == 0
        %     if Allpatchrew(k-1,8) == 0 && visited(1,8)==1
        %         g = 0;
        %     end
        %     W(1,8) = W(1,8) + g/4;
        %     R(1,8) = R(1,8) + g/4;
        %     g=tem;
        %     if Allpatchrew(k-1,R1 + 3) == 0 && visited(1,R1+3)==1
        %         g = 0;
        %     end
        %     W(1, R1 + 3) = W(1, R1 + 3) + g/4;
        %     R(1, R1 + 3) = R(1, R1 +3) + g/4;
        %     g=tem;
        % elseif R1 - 3 == -1
        %     if Allpatchrew(k-1,7) == 0 && visited(1,7)==1
        %         g = 0;
        %     end
        %     W(1,7) = W(1,7) +g/4;
        %     R(1,7) = R(1,7) + g/4;
        %     g=tem;
        %     if Allpatchrew(k-1,R1 + 3) == 0 && visited(1,R1 + 3)==1
        %         g = 0;
        %     end
        %     W(1, R1 + 3) = W(1, R1 + 3) + g/4;
        %     R(1, R1 + 3) = R(1, R1 +3) + g/4;
        %     g=tem;
        % elseif R1 - 3 == -2
        %     if Allpatchrew(k-1,6) == 0 && visited(1,6)==1
        %         g = 0;
        %     end
        %     W(1,6) = W(1,6) + g/4;
        %     R(1,6) = R(1,6) + g/4;
        %     g=tem;
        %     if Allpatchrew(k-1,R1 + 3) == 0 && visited(1,R1 + 3)==1
        %         g = 0;
        %     end
        %     W(1, R1 + 3) = W(1, R1 + 3) + g/4;
        %     R(1, R1 + 3) = R(1, R1 +3) + g/4;
        %     g=tem;
        % else 
        %     if Allpatchrew(k-1,R1 - 3) == 0 && visited(1,R1 - 3)==1
        %         g = 0;
        %     end
        %     W(1, R1 - 3) = W(1, R1 - 3) + g/4;
        %     R(1, R1 - 3) = R(1, R1- 3) + g/4;
        %     g=tem;
        %     if Allpatchrew(k-1,R1 + 3) == 0 && visited(1,R1+3)==1
        %         g = 0;
        %     end
        %     W(1, R1 + 3) = W(1, R1 +3) + g/4;
        %     R(1, R1 + 3) = R(1, R1 +3) + g/4;
        %     g=tem;
        % end
        

        
        % set up RL policy with sticky and compression
        % RL policy with stability
        
        % W_rl = Q(1,:) + stick*side + chunk*bs;
        % W_rl = W_rl - max(W_rl); % subtract max for numerical stability
        % bRL = exp(beta * W_rl);
        % sum_bRL = sum(bRL);
        % if sum_bRL < 1e-8 || any(isnan(bRL))
        %     bRL = ones(1, ns) / ns;  % fallback to uniform policy
        % else
        %     bRL = epsilon/ns + (1-epsilon) * bRL / sum_bRL;
        % end
        % 
        % % WM policy with stability
        % W_wm = WM(1,:) + stick*side + chunk*bs;
        % W_wm = W_wm - max(W_wm);  % subtract max for numerical stability
        % bWM = exp(beta * W_wm);
        % sum_bWM = sum(bWM);
        % if sum_bWM < 1e-8 || any(isnan(bWM))
        %     bWM = ones(1, ns) / ns;  % fallback to uniform policy
        % else
        %     bWM = epsilon/ns + (1-epsilon) * bWM / sum_bWM;
        % end
        % 
        % 
        % 
        % assert(abs(sum(bRL) - 1) < 1e-6, 'bRL does not sum to 1');
        % assert(abs(sum(bWM) - 1) < 1e-6, 'bWM does not sum to 1');
        bs= 0;
        t = Q(1,R1);
        W =  Q(1,:)+stick*side+chunk*bs;
        if r==0 
            W(1,R1) = t;
        end
        epsilon = 1e-3;
        
        bRL = exp(betarl*W + epsilon);
        bRL = bRL/sum(bRL);
        % include random lapses
        % bRL = bRL/sum(bRL);
        
        % set up WM policy with sticky and compression
        t = WM(1,R1);
        W =  WM(1,:)+stick*side+chunk*bs;
        if r==0 
            W(1,R1) = t;
        end
        bWM = exp(betawm*W + epsilon);
        bWM = bWM/sum(bRL);
        % include random lapseszz
        % bWM = bWM/sum(bWM);
        % overall policy is the mixture
        for s=1:ns
            WM(1,s) = WM(1,s) - forget*(WM(1,s));
        end
        % overall policy is the mixture
        
        for i = 1:ns
            b(1,i) = w(1,i)*bWM(1,i) + (1-w(1,i))*bRL(1,i);
        
        end
        b = b/sum(b);
        
        % lt = log(b(AllwPat(k)+1));
        
        
        if b(AllwPat(k)+1)==max(b)
           
            lt = 1.5+k*0.1;
           
        else 
            lt = 0;
           
        end
        if AllwPat(k)+1 == AllwPat(k-1)+1
            cn=cn+1;
        else 
            cn =0;
        end
        % lt = lt + cn*0.3;
        % for i = 1:ns
        %     if i ~= AllwPat(k)+1
        %         if b(i)<1
        %             lt = lt + (log(1-b(i)));
        %         else
        %             lt = lt + (log(1-b(i)+0.1));
        %         end
        %     end
        % end
        
        reward = p;
        % increment
        if ~isnan(lt)
            llh = llh + lt;
            ls(k)=lt;
        
        end
    
    end

end


end
