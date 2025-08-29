% Read the entire CSV file into a cell array
data = readcell('Trap-Lining__Aditi__nili1707@oksbi___22_female_2022-11-07T19_33_00.979Z.csv');

% Convert the cell array to a string array
dataStr = string(data);

% Identify separator rows
separatorRows = all(dataStr == "-1", 2);

% Find the indices of separator rows
sepIndices = find(separatorRows);

% Extract tables based on the separator indices
tables = {};
start = 1;
for i = 1:length(sepIndices)
    endRow = sepIndices(i) - 1;
    if endRow >= start
        tables{i} = data(start:endRow, :);
    end
    start = sepIndices(i) + 1;
end

% Process each table
matlabTables = {};
for i = 1:length(tables)
    header = tables{i}(1, :);
    tableData = tables{i}(2:end, :);
    % Create a MATLAB table
    matlabTable = cell2table(tableData, 'VariableNames', header);
    
    % Optional: Convert time column to duration
    if any(strcmp(header, 'time'))
        timeStr = matlabTable.time;
        timeDur = duration(str2double(timeStr), 'InputFormat', 'HH:mm:ss.SSS');
        matlabTable.time = timeDur;
    end
    
    matlabTables{i} = matlabTable;
end

% Save the tables to a MAT file
save('Trap-Lining_data_Aditi.mat', 'matlabTables');