document.addEventListener('DOMContentLoaded', () => {
    // API Endpoints
    const API_STATUS = '/api/status';
    const API_DOCUMENTS = '/api/documents';
    const API_UPLOAD = '/api/upload';
    const API_QUERY = '/api/query';

    // State Management
    let systemStatus = { total_chunks: 0, total_documents: 0, device: 'CPU' };
    let theme = localStorage.getItem('theme') || 'dark';

    // DOM Elements
    const htmlEl = document.documentElement;
    const themeToggleBtn = document.getElementById('btn-theme-toggle');
    const clearChatBtn = document.getElementById('btn-clear-chat');
    
    const generationModeSelect = document.getElementById('generation-mode');
    const apiKeyContainer = document.getElementById('api-key-container');
    const apiKeyInput = document.getElementById('api-key');
    const topKSlider = document.getElementById('top-k-slider');
    const topKVal = document.getElementById('top-k-val');
    
    const dropZone = document.getElementById('drop-zone');
    const fileInput = document.getElementById('file-input');
    const uploadProgressList = document.getElementById('upload-progress-list');
    const documentList = document.getElementById('document-list');
    
    const systemStatusText = document.querySelector('#system-status .status-text');
    const systemStatusBadge = document.getElementById('system-status');
    const statDocs = document.getElementById('stat-docs');
    const statChunks = document.getElementById('stat-chunks');
    const statDevice = document.getElementById('stat-device');
    
    const chatMessages = document.getElementById('chat-messages');
    const chatForm = document.getElementById('chat-form');
    const queryInput = document.getElementById('query-input');
    const btnSend = document.getElementById('btn-send');
    
    const attributionBody = document.getElementById('attribution-body');
    const sourceCountBadge = document.getElementById('source-count');
    
    const reasoningBody = document.getElementById('reasoning-body');
    const traceStepsBadge = document.getElementById('trace-steps');
    
    const chunkSizeInput = document.getElementById('chunk-size');
    const chunkOverlapInput = document.getElementById('chunk-overlap');
    
    const engineHint = document.getElementById('engine-hint');

    // Initialize Theme
    htmlEl.setAttribute('data-theme', theme);
    updateThemeIcon();

    // Toggle API Key visibility and engine hint
    function updateEngineUI() {
        const mode = generationModeSelect.value;
        if (mode === 'extractive') {
            apiKeyContainer.style.display = 'none';
            engineHint.innerHTML = '<i class="fa-solid fa-bolt"></i> Simple extractive pipeline (offline)';
        } else if (mode === 'agentic') {
            apiKeyContainer.style.display = 'flex';
            apiKeyInput.placeholder = 'Enter Gemini or HF key...';
            engineHint.innerHTML = '<i class="fa-solid fa-diagram-project"></i> LangGraph multi-hop agentic pipeline';
        } else {
            apiKeyContainer.style.display = 'flex';
            apiKeyInput.placeholder = 'Optional or enter key...';
            engineHint.innerHTML = '<i class="fa-solid fa-cloud"></i> Simple RAG with API generation';
        }
    }
    generationModeSelect.addEventListener('change', updateEngineUI);
    updateEngineUI();

    // Theme Toggle
    themeToggleBtn.addEventListener('click', () => {
        theme = theme === 'dark' ? 'light' : 'dark';
        htmlEl.setAttribute('data-theme', theme);
        localStorage.setItem('theme', theme);
        updateThemeIcon();
    });

    function updateThemeIcon() {
        const icon = themeToggleBtn.querySelector('i');
        if (theme === 'dark') {
            icon.className = 'fa-solid fa-sun';
            themeToggleBtn.title = 'Switch to Light Mode';
        } else {
            icon.className = 'fa-solid fa-moon';
            themeToggleBtn.title = 'Switch to Dark Mode';
        }
    }

    // Top-K Slider
    topKSlider.addEventListener('input', (e) => {
        topKVal.textContent = e.target.value;
    });

    // Clear Chat
    clearChatBtn.addEventListener('click', () => {
        chatMessages.innerHTML = `
            <div class="message system-message">
                <div class="message-content">
                    <h3><i class="fa-solid fa-sparkles"></i> Chat history cleared</h3>
                    <p>Ask a new question based on your indexed library.</p>
                </div>
            </div>
        `;
        clearAttributions();
        clearReasoningTrace();
    });

    // Clear attributions panel
    function clearAttributions() {
        sourceCountBadge.textContent = '0 chunks matched';
        attributionBody.innerHTML = `
            <div class="empty-attribution-msg">
                <i class="fa-solid fa-crosshairs"></i>
                <p>Submit a query to view retrieved document segments and confidence scores.</p>
            </div>
        `;
    }

    // Clear reasoning trace panel
    function clearReasoningTrace() {
        traceStepsBadge.textContent = '0 steps';
        reasoningBody.innerHTML = `
            <div class="empty-reasoning-msg">
                <i class="fa-solid fa-diagram-project"></i>
                <p>Submit a query to see the agent's step-by-step reasoning process.</p>
            </div>
        `;
    }

    // Fetch System Status
    async function fetchStatus() {
        try {
            const response = await fetch(API_STATUS);
            if (response.ok) {
                const data = await response.json();
                systemStatus = data;
                
                systemStatusBadge.className = 'status-badge';
                systemStatusText.textContent = 'Backend Connected';
                statDocs.textContent = data.total_documents;
                statChunks.textContent = data.total_chunks;
                statDevice.textContent = data.device.toUpperCase();
            } else {
                setDisconnectedUI();
            }
        } catch (error) {
            console.error('Error fetching system status:', error);
            setDisconnectedUI();
        }
    }

    function setDisconnectedUI() {
        systemStatusBadge.className = 'status-badge disconnected';
        systemStatusText.textContent = 'Offline';
        statDevice.textContent = 'N/A';
    }

    // Fetch Indexed Documents
    async function fetchDocuments() {
        try {
            const response = await fetch(API_DOCUMENTS);
            if (response.ok) {
                const docs = await response.json();
                renderDocumentList(docs);
            }
        } catch (error) {
            console.error('Error fetching documents:', error);
        }
    }

    function renderDocumentList(docs) {
        if (!docs || docs.length === 0) {
            documentList.innerHTML = '<li class="empty-list-msg">No documents uploaded yet</li>';
            return;
        }

        documentList.innerHTML = '';
        docs.forEach(doc => {
            const li = document.createElement('li');
            li.className = 'doc-item';
            
            const isPdf = doc.filename.toLowerCase().endsWith('.pdf');
            const fileIcon = isPdf ? 'fa-file-pdf' : 'fa-file-lines';
            
            li.innerHTML = `
                <span class="doc-icon"><i class="fa-solid ${fileIcon}"></i></span>
                <div class="doc-details">
                    <span class="doc-name" title="${doc.filename}">${doc.filename}</span>
                    <span class="doc-meta">${doc.chunks_count} chunks</span>
                </div>
                <div class="doc-actions">
                    <button class="btn-delete-doc" data-filename="${doc.filename}" title="Delete document">
                        <i class="fa-solid fa-trash-can"></i>
                    </button>
                </div>
            `;
            
            li.querySelector('.btn-delete-doc').addEventListener('click', async (e) => {
                const filename = e.currentTarget.getAttribute('data-filename');
                if (confirm(`Are you sure you want to delete and un-index "${filename}"?`)) {
                    await deleteDocument(filename);
                }
            });
            
            documentList.appendChild(li);
        });
    }

    async function deleteDocument(filename) {
        addLogMessage(`System: Un-indexing file "${filename}"...`);
        try {
            const response = await fetch(`${API_DOCUMENTS}/${encodeURIComponent(filename)}`, {
                method: 'DELETE'
            });
            if (response.ok) {
                addLogMessage(`System: Successfully removed "${filename}" from the system.`);
                await fetchStatus();
                await fetchDocuments();
            } else {
                const err = await response.json();
                addLogMessage(`System Error: Failed to delete "${filename}": ${err.detail || response.statusText}`);
            }
        } catch (error) {
            addLogMessage(`System Error: Connection error while deleting "${filename}".`);
            console.error(error);
        }
    }

    function addLogMessage(text) {
        const div = document.createElement('div');
        div.className = 'message log-message';
        div.innerHTML = `
            <div class="message-content">
                <i class="fa-solid fa-circle-info"></i>
                <span>${text}</span>
            </div>
        `;
        chatMessages.appendChild(div);
        chatMessages.scrollTop = chatMessages.scrollHeight;
    }

    // Drag and Drop Uploader
    ['dragenter', 'dragover'].forEach(eventName => {
        dropZone.addEventListener(eventName, (e) => {
            e.preventDefault();
            dropZone.classList.add('dragover');
        }, false);
    });

    ['dragleave', 'drop'].forEach(eventName => {
        dropZone.addEventListener(eventName, (e) => {
            e.preventDefault();
            dropZone.classList.remove('dragover');
        }, false);
    });

    dropZone.addEventListener('drop', (e) => {
        const dt = e.dataTransfer;
        const files = dt.files;
        handleFiles(files);
    });

    fileInput.addEventListener('change', (e) => {
        const files = e.target.files;
        handleFiles(files);
    });

    function handleFiles(files) {
        if (!files || files.length === 0) return;
        Array.from(files).forEach(file => {
            uploadFile(file);
        });
    }

    // File Upload Handler
    async function uploadFile(file) {
        const ext = file.name.split('.').pop().toLowerCase();
        if (ext !== 'pdf' && ext !== 'txt') {
            alert(`File "${file.name}" is not supported. Please upload PDF or TXT files.`);
            return;
        }

        const progressId = 'prog-' + Math.random().toString(36).substr(2, 9);
        const progressCard = document.createElement('div');
        progressCard.className = 'progress-item';
        progressCard.id = progressId;
        progressCard.innerHTML = `
            <div class="progress-info">
                <span class="progress-filename" title="${file.name}">${file.name}</span>
                <span class="progress-pct">0%</span>
            </div>
            <div class="progress-bar-bg">
                <div class="progress-bar-fill"></div>
            </div>
        `;
        uploadProgressList.appendChild(progressCard);

        const pctText = progressCard.querySelector('.progress-pct');
        const fillBar = progressCard.querySelector('.progress-bar-fill');

        const formData = new FormData();
        formData.append('file', file);
        formData.append('chunkSize', chunkSizeInput.value);
        formData.append('chunkOverlap', chunkOverlapInput.value);

        addLogMessage(`System: Uploading and parsing document "${file.name}"...`);

        try {
            const xhr = new XMLHttpRequest();
            
            xhr.upload.addEventListener('progress', (e) => {
                if (e.lengthComputable) {
                    const percent = Math.round((e.loaded / e.total) * 100);
                    const displayedPercent = Math.min(percent, 90);
                    pctText.textContent = `${displayedPercent}%`;
                    fillBar.style.width = `${displayedPercent}%`;
                }
            });

            xhr.addEventListener('readystatechange', async () => {
                if (xhr.readyState === 4) {
                    if (xhr.status >= 200 && xhr.status < 300) {
                        const res = JSON.parse(xhr.responseText);
                        
                        pctText.textContent = 'Indexed';
                        fillBar.style.width = '100%';
                        progressCard.classList.add('success');
                        
                        addLogMessage(`System: Successfully indexed "${file.name}" (${res.chunks_count} chunks created).`);
                        
                        await fetchStatus();
                        await fetchDocuments();
                        
                        setTimeout(() => progressCard.remove(), 4000);
                    } else {
                        let errMsg = xhr.statusText;
                        try {
                            const errJson = JSON.parse(xhr.responseText);
                            errMsg = errJson.detail || errMsg;
                        } catch (e) {}
                        
                        pctText.textContent = 'Error';
                        fillBar.style.width = '100%';
                        fillBar.style.backgroundColor = 'var(--accent-rose)';
                        progressCard.classList.add('error');
                        
                        addLogMessage(`System Error: Failed to index "${file.name}". Details: ${errMsg}`);
                    }
                }
            });

            xhr.open('POST', API_UPLOAD);
            xhr.send(formData);
        } catch (error) {
            pctText.textContent = 'Failed';
            progressCard.classList.add('error');
            addLogMessage(`System Error: Connection error uploading "${file.name}".`);
            console.error(error);
        }
    }

    // Markdown Parser
    function parseMarkdown(text) {
        if (!text) return '';
        
        let html = text;
        
        // Escape HTML tags
        html = html.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
        
        // Bold **text**
        html = html.replace(/\*\*([\s\S]*?)\*\*/g, '<strong>$1</strong>');
        
        // Code `code`
        html = html.replace(/`([^`]+)`/g, '<code>$1</code>');
        
        // Paragraphs and lists
        const paragraphs = html.split('\n\n');
        html = paragraphs.map(p => {
            p = p.trim();
            if (!p) return '';
            
            if (p.startsWith('- ') || p.startsWith('* ')) {
                const items = p.split(/\n[-*]\s+/);
                items[0] = items[0].replace(/^[-*]\s+/, '');
                const listItems = items.map(item => `<li>${item.replace(/\n/g, '<br>')}</li>`).join('');
                return `<ul>${listItems}</ul>`;
            }
            
            return `<p>${p.replace(/\n/g, '<br>')}</p>`;
        }).join('');

        return html;
    }

    // ─────────────────────────────────────────
    // Reasoning Trace Renderer
    // ─────────────────────────────────────────

    const NODE_ICONS = {
        'Orchestrator': 'fa-solid fa-compass',
        'Retriever': 'fa-solid fa-magnifying-glass',
        'Critic': 'fa-solid fa-clipboard-check',
        'Query Refiner': 'fa-solid fa-pen-ruler',
        'Generator': 'fa-solid fa-wand-magic-sparkles',
        'Direct Answer': 'fa-solid fa-comment-dots',
        'Simple RAG': 'fa-solid fa-bolt',
    };

    const NODE_COLORS = {
        'Orchestrator': 'var(--accent-blue)',
        'Retriever': 'var(--accent-teal)',
        'Critic': 'var(--accent-violet)',
        'Query Refiner': 'var(--accent-rose)',
        'Generator': 'var(--gradient-accent)',
        'Direct Answer': 'var(--accent-blue)',
        'Simple RAG': 'var(--accent-teal)',
    };

    function renderReasoningTrace(trace) {
        if (!trace || trace.length === 0) {
            clearReasoningTrace();
            return;
        }

        traceStepsBadge.textContent = `${trace.length} step${trace.length > 1 ? 's' : ''}`;
        reasoningBody.innerHTML = '';

        const timeline = document.createElement('div');
        timeline.className = 'reasoning-timeline';

        trace.forEach((step, idx) => {
            const isLast = idx === trace.length - 1;
            const icon = NODE_ICONS[step.node] || 'fa-solid fa-circle';
            const color = NODE_COLORS[step.node] || 'var(--text-secondary)';

            const stepEl = document.createElement('div');
            stepEl.className = `trace-step ${isLast ? 'trace-step-final' : ''}`;
            
            stepEl.innerHTML = `
                <div class="trace-connector">
                    <div class="trace-dot" style="background: ${color}; box-shadow: 0 0 8px ${color};">
                        <i class="${icon}"></i>
                    </div>
                    ${!isLast ? '<div class="trace-line"></div>' : ''}
                </div>
                <div class="trace-content">
                    <div class="trace-header">
                        <span class="trace-node-name">${step.node}</span>
                        <span class="trace-step-num">Step ${step.step}</span>
                    </div>
                    <p class="trace-detail">${escapeHtml(step.detail)}</p>
                </div>
            `;

            timeline.appendChild(stepEl);
        });

        reasoningBody.appendChild(timeline);
    }

    function escapeHtml(text) {
        const div = document.createElement('div');
        div.textContent = text;
        return div.innerHTML;
    }

    // ─────────────────────────────────────────
    // Agent Progress Indicator
    // ─────────────────────────────────────────

    function showAgentProgress() {
        const mode = generationModeSelect.value;
        if (mode !== 'agentic') return null;

        const progressEl = document.createElement('div');
        progressEl.className = 'agent-progress';
        progressEl.id = 'agent-progress-indicator';
        progressEl.innerHTML = `
            <div class="agent-progress-inner">
                <div class="agent-step-indicator">
                    <span class="agent-step active" data-step="orchestrator">
                        <i class="fa-solid fa-compass"></i>
                        <span>Orchestrating</span>
                    </span>
                    <span class="agent-step-arrow"><i class="fa-solid fa-chevron-right"></i></span>
                    <span class="agent-step" data-step="retriever">
                        <i class="fa-solid fa-magnifying-glass"></i>
                        <span>Retrieving</span>
                    </span>
                    <span class="agent-step-arrow"><i class="fa-solid fa-chevron-right"></i></span>
                    <span class="agent-step" data-step="critic">
                        <i class="fa-solid fa-clipboard-check"></i>
                        <span>Critiquing</span>
                    </span>
                    <span class="agent-step-arrow"><i class="fa-solid fa-chevron-right"></i></span>
                    <span class="agent-step" data-step="generator">
                        <i class="fa-solid fa-wand-magic-sparkles"></i>
                        <span>Generating</span>
                    </span>
                </div>
                <div class="agent-progress-bar">
                    <div class="agent-progress-fill"></div>
                </div>
            </div>
        `;
        chatMessages.appendChild(progressEl);
        chatMessages.scrollTop = chatMessages.scrollHeight;

        // Animate through steps
        let currentStep = 0;
        const steps = progressEl.querySelectorAll('.agent-step');
        const fill = progressEl.querySelector('.agent-progress-fill');
        
        const interval = setInterval(() => {
            currentStep++;
            if (currentStep < steps.length) {
                steps[currentStep].classList.add('active');
                fill.style.width = `${((currentStep + 1) / steps.length) * 100}%`;
            } else {
                clearInterval(interval);
            }
        }, 800);

        return { element: progressEl, interval };
    }

    function removeAgentProgress(progress) {
        if (progress) {
            if (progress.interval) clearInterval(progress.interval);
            if (progress.element) progress.element.remove();
        }
    }

    // ─────────────────────────────────────────
    // Submit Query
    // ─────────────────────────────────────────

    chatForm.addEventListener('submit', async (e) => {
        e.preventDefault();
        const query = queryInput.value.trim();
        if (!query) return;

        appendMessage('user', query);
        queryInput.value = '';

        const loadingId = appendLoadingBubble();
        const agentProgress = showAgentProgress();
        
        toggleFormState(true);

        try {
            const response = await fetch(API_QUERY, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    query: query,
                    mode: generationModeSelect.value,
                    apiKey: apiKeyInput.value.trim() || null,
                    topK: parseInt(topKSlider.value)
                })
            });

            removeMessage(loadingId);
            removeAgentProgress(agentProgress);

            if (response.ok) {
                const data = await response.json();
                appendMessage('assistant', data.answer);
                renderAttributions(data.sources);
                renderReasoningTrace(data.reasoning_trace || []);
            } else {
                let errText = 'Server returned an error';
                try {
                    const errData = await response.json();
                    errText = errData.detail || errText;
                } catch (e) {}
                appendMessage('assistant', `**Error generating answer:** ${errText}\n\nPlease try changing generation mode or checking settings.`);
                clearAttributions();
                clearReasoningTrace();
            }
        } catch (error) {
            removeMessage(loadingId);
            removeAgentProgress(agentProgress);
            appendMessage('assistant', `**Connection Error:** Could not contact backend API server. Make sure FastAPI server is running.`);
            clearAttributions();
            clearReasoningTrace();
            console.error(error);
        } finally {
            toggleFormState(false);
        }
    });

    function toggleFormState(disabled) {
        queryInput.disabled = disabled;
        btnSend.disabled = disabled;
        if (disabled) {
            btnSend.classList.add('disabled');
        } else {
            btnSend.classList.remove('disabled');
            queryInput.focus();
        }
    }

    function appendMessage(role, text) {
        const div = document.createElement('div');
        div.className = `message ${role}-message`;
        const avatarIcon = role === 'user' ? '<i class="fa-solid fa-user"></i>' : '<i class="fa-solid fa-microchip"></i>';
        
        div.innerHTML = `
            <div class="message-avatar">${avatarIcon}</div>
            <div class="message-content">
                ${parseMarkdown(text)}
            </div>
        `;
        chatMessages.appendChild(div);
        chatMessages.scrollTop = chatMessages.scrollHeight;
        return div;
    }

    function appendLoadingBubble() {
        const id = 'loader-' + Date.now();
        const div = document.createElement('div');
        div.className = 'message assistant-message';
        div.id = id;
        div.innerHTML = `
            <div class="message-avatar"><i class="fa-solid fa-spinner fa-spin-fast"></i></div>
            <div class="message-content">
                <div class="loading-dots">
                    <span></span>
                    <span></span>
                    <span></span>
                </div>
            </div>
        `;
        chatMessages.appendChild(div);
        chatMessages.scrollTop = chatMessages.scrollHeight;
        return id;
    }

    function removeMessage(id) {
        const el = document.getElementById(id);
        if (el) el.remove();
    }

    // Render attributions
    function renderAttributions(sources) {
        if (!sources || sources.length === 0) {
            clearAttributions();
            return;
        }

        sourceCountBadge.textContent = `${sources.length} chunk${sources.length > 1 ? 's' : ''} matched`;
        attributionBody.innerHTML = '';

        sources.forEach((source, idx) => {
            const card = document.createElement('div');
            card.className = 'source-card';
            
            const scoreVal = source.score;
            const scorePercent = Math.round(scoreVal * 100);
            
            let scoreClass = 'score-low';
            if (scoreVal >= 0.70) scoreClass = 'score-high';
            else if (scoreVal >= 0.40) scoreClass = 'score-med';
            
            const isPdf = source.metadata.source.toLowerCase().endsWith('.pdf');
            const pageInfo = isPdf ? `Page ${source.metadata.page || 'N/A'}` : `Chunk ${source.metadata.chunk_idx + 1}`;
            
            card.innerHTML = `
                <div class="source-card-header">
                    <span class="source-title" title="${source.metadata.source}">${source.metadata.source}</span>
                    <div class="source-score-container ${scoreClass}">
                        <span class="source-score-pct">${scorePercent}% Match</span>
                        <div class="match-bar">
                            <div class="match-bar-fill" style="width: ${scorePercent}%"></div>
                        </div>
                    </div>
                </div>
                <div class="source-card-body">
                    "${source.text}"
                </div>
                <div class="source-card-footer">
                    <span>${pageInfo}</span>
                    <span>Score: ${scoreVal.toFixed(4)}</span>
                </div>
            `;
            
            card.addEventListener('click', () => {
                card.style.transform = 'scale(0.98)';
                setTimeout(() => { card.style.transform = ''; }, 150);
            });

            attributionBody.appendChild(card);
        });
    }

    // Initial load
    async function init() {
        await fetchStatus();
        await fetchDocuments();
    }
    
    init();
});
