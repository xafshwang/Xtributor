import re

def parse_beamline_data(file_content):
    metadata = {}
    
    # 1. 메타데이터(헤더) 영역과 수치 데이터 영역 분리
    data_start_idx = file_content.find("Energy(eV)")
    if data_start_idx != -1:
        header_section = file_content[:data_start_idx]
    else:
        header_section = file_content 
        
    # 2. 메타데이터 싹쓸이 추출 (동적 파싱)
    lines = header_section.strip().split('\n')
    
    for line in lines:
        if "Data were collected from" in line:
            beamline_match = re.search(r"from (.*?) in", line)
            if beamline_match:
                metadata['Beamline'] = beamline_match.group(1).strip()
                
        clean_line = re.sub(r"\\", "", line)
        chunks = clean_line.split('\t')
        
        last_key = None
        
        for chunk in chunks:
            chunk = chunk.strip()
            if not chunk: continue
            
            parsed_key = None
            parsed_val = None
            
            if ':' in chunk or '(' in chunk:
                depth = 0
                split_idx = -1
                for i, char in enumerate(chunk):
                    if char == '(': depth += 1
                    elif char == ')': depth -= 1
                    elif char == ':' and depth == 0:
                        split_idx = i
                        break
                        
                if split_idx != -1:
                    parsed_key = chunk[:split_idx].strip()
                    parsed_val = chunk[split_idx+1:].strip()
                elif '(' in chunk and ':' in chunk:
                    idx = chunk.find('(')
                    parsed_key = chunk[:idx].strip()
                    parsed_val = chunk[idx:].strip()
            
            if parsed_key and parsed_val is not None:
                last_key = parsed_key
                try:
                    if "." in parsed_val:
                        metadata[last_key] = float(parsed_val)
                    else:
                        metadata[last_key] = int(parsed_val)
                except ValueError:
                    metadata[last_key] = parsed_val
            elif last_key:
                current_val = str(metadata[last_key])
                metadata[last_key] = current_val + "    " + chunk

    # 3. 수치 데이터 처리
    if data_start_idx != -1:
        data_section = file_content[data_start_idx:].strip().split('\n')
        
        header_line = data_section[0]
        col_names = [c.strip() for c in header_line.split('\t') if c.strip()]
        
        if len(col_names) <= 1:
            col_names = [c.strip() for c in header_line.split() if c.strip()]
            
        data_lines = data_section[1:]
        numeric_data = []
        
        for d_line in data_lines:
            if d_line.strip():
                c_line = re.sub(r"\\", "", d_line)
                values = c_line.split()
                
                if len(values) > 0:
                    row_dict = {}
                    for i in range(min(len(col_names), len(values))):
                        try:
                            row_dict[col_names[i]] = float(values[i])
                        except ValueError:
                            row_dict[col_names[i]] = values[i]
                            
                    numeric_data.append(row_dict)
                    
        # 🟢 [수정] 중복되는 'Scan Points', 'Data Rows' 강제 주입 코드 제거
        metadata['scan_data'] = numeric_data 
        metadata['Data Columns'] = len(col_names) if numeric_data else 0
        metadata['Column Names'] = col_names

    # ---------------------------------------------------------
    # 4. 메타데이터 커스텀 후처리
    # ---------------------------------------------------------
    
    # [1] Gas ratio 키워드 -> I0
    if 'Gas ratio' in metadata:
        val = str(metadata['Gas ratio'])
        match = re.search(r'\((.*?)\)', val)
        metadata['I0'] = match.group(1).strip() if match else val
        del metadata['Gas ratio']
        
    # [2] It & Ir 괄호 추출
    if 'It & Ir' in metadata:
        val = str(metadata['It & Ir'])
        match = re.search(r'\((.*?)\)', val)
        if match:
            metadata['It & Ir'] = match.group(1).strip()

    # [3] 🟢 SRB 항목 앞의 '=' 기호 제거
    if 'SRB' in metadata:
        val = str(metadata['SRB']).strip()
        if val.startswith('='):
            metadata['SRB'] = val[1:].strip()

    return metadata