function llh = MEM_llh(theta,expe_data,M)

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
llh=0;
for bl = blocks
    
    Tb = find(Allblocks == bl);
    choices = AllwPat(Tb);
    ns = AllPatch(Tb);
    ns=ns(1);
    Allpatchrew = expe_data(Tb,5:5+ns-1);
    Q = zeros(1,ns);
    cnt = zeros(1,ns);
    L = zeros(1,ns);
    S = zeros(1,ns);
    P = zeros(1,ns);
    for k = 2:length(choices)
        
        %s = stimuli(k-1);S
        
        choice = choices(k-1)+1;
        rewards = AllReward(Tb);
        r = rewards(k-1);
         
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
        P = P/sum(P);
        
        lt = log(P(1,choice));
        for i = 1:ns
            if i ~= choice
                lt = lt + (2*log(1-P(i)));
            end
            
        end
        llh = llh + lt;
    end
end
llh = -llh;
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