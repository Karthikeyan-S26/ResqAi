/**
 * RAPID-100 Emergency Triage System
 * Dashboard JavaScript
 */

// ============================================
// Configuration
// ============================================

const API_BASE = '';  // Same origin

const SEVERITY_CLASSES = {
    1: 'low',
    2: 'moderate',
    3: 'high',
    4: 'severe',
    5: 'critical'
};

const DEPARTMENT_ICONS = {
    'ambulance': '🚑',
    'fire_department': '🚒',
    'police': '🚓'
};

const DEPARTMENT_NAMES = {
    'ambulance': 'Ambulance',
    'fire_department': 'Fire Dept',
    'police': 'Police'
};

// ============================================
// State
// ============================================

let currentTab = 'audio';
let selectedFile = null;
let isRecording = false;
let mediaRecorder = null;
let audioChunks = [];
let recordingTimer = null;
let recordingSeconds = 0;
let currentTriageId = null;

// ============================================
// DOM Elements
// ============================================

const elements = {
    // Tabs
    tabBtns: document.querySelectorAll('.tab-btn'),
    audioTab: document.getElementById('audioTab'),
    textTab: document.getElementById('textTab'),
    recordTab: document.getElementById('recordTab'),
    
    // Audio upload
    uploadZone: document.getElementById('uploadZone'),
    audioInput: document.getElementById('audioInput'),
    fileInfo: document.getElementById('fileInfo'),
    fileName: document.getElementById('fileName'),
    clearFile: document.getElementById('clearFile'),
    
    // Text input
    textInput: document.getElementById('textInput'),
    
    // Recording
    recordBtn: document.getElementById('recordBtn'),
    recordStatus: document.getElementById('recordStatus'),
    recordTimer: document.getElementById('recordTimer'),
    
    // Processing
    processBtn: document.getElementById('processBtn'),
    processingStatus: document.getElementById('processingStatus'),
    statusText: document.getElementById('statusText'),
    
    // Results
    noResult: document.getElementById('noResult'),
    resultContainer: document.getElementById('resultContainer'),
    severityBadge: document.getElementById('severityBadge'),
    severityLevel: document.getElementById('severityLevel'),
    severityLabel: document.getElementById('severityLabel'),
    categoryValue: document.getElementById('categoryValue'),
    confidenceFill: document.getElementById('confidenceFill'),
    confidenceText: document.getElementById('confidenceText'),
    transcriptText: document.getElementById('transcriptText'),
    departments: document.getElementById('departments'),
    responseTime: document.getElementById('responseTime'),
    triageId: document.getElementById('triageId'),
    dispatchBtn: document.getElementById('dispatchBtn'),
    newCallBtn: document.getElementById('newCallBtn'),
    
    // History
    filterStatus: document.getElementById('filterStatus'),
    filterSeverity: document.getElementById('filterSeverity'),
    callList: document.getElementById('callList'),
    refreshBtn: document.getElementById('refreshBtn'),
    
    // Stats
    totalCalls: document.getElementById('totalCalls'),
    criticalCalls: document.getElementById('criticalCalls'),
    todayCalls: document.getElementById('todayCalls'),
    
    // Toast
    toast: document.getElementById('toast'),
    toastIcon: document.getElementById('toastIcon'),
    toastMessage: document.getElementById('toastMessage')
};

// ============================================
// Tab Navigation
// ============================================

function switchTab(tabName) {
    currentTab = tabName;
    
    // Update tab buttons
    elements.tabBtns.forEach(btn => {
        btn.classList.toggle('active', btn.dataset.tab === tabName);
    });
    
    // Update tab content
    document.querySelectorAll('.tab-content').forEach(content => {
        content.classList.remove('active');
    });
    
    const tabContent = document.getElementById(`${tabName}Tab`);
    if (tabContent) {
        tabContent.classList.add('active');
    }
}

elements.tabBtns.forEach(btn => {
    btn.addEventListener('click', () => switchTab(btn.dataset.tab));
});

// ============================================
// Audio Upload
// ============================================

// Click to upload
elements.uploadZone.addEventListener('click', () => {
    elements.audioInput.click();
});

// File selected
elements.audioInput.addEventListener('change', (e) => {
    const file = e.target.files[0];
    if (file) {
        handleFileSelect(file);
    }
});

// Drag and drop
elements.uploadZone.addEventListener('dragover', (e) => {
    e.preventDefault();
    elements.uploadZone.classList.add('dragover');
});

elements.uploadZone.addEventListener('dragleave', () => {
    elements.uploadZone.classList.remove('dragover');
});

elements.uploadZone.addEventListener('drop', (e) => {
    e.preventDefault();
    elements.uploadZone.classList.remove('dragover');
    
    const file = e.dataTransfer.files[0];
    if (file && file.type.startsWith('audio/')) {
        handleFileSelect(file);
    } else {
        showToast('Please upload an audio file', 'error');
    }
});

function handleFileSelect(file) {
    selectedFile = file;
    elements.fileName.textContent = file.name;
    elements.fileInfo.style.display = 'flex';
    elements.uploadZone.style.display = 'none';
}

elements.clearFile.addEventListener('click', () => {
    selectedFile = null;
    elements.audioInput.value = '';
    elements.fileInfo.style.display = 'none';
    elements.uploadZone.style.display = 'block';
});

// ============================================
// Audio Recording
// ============================================

elements.recordBtn.addEventListener('click', toggleRecording);

async function toggleRecording() {
    if (isRecording) {
        stopRecording();
    } else {
        await startRecording();
    }
}

async function startRecording() {
    try {
        const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
        
        mediaRecorder = new MediaRecorder(stream);
        audioChunks = [];
        
        mediaRecorder.ondataavailable = (e) => {
            audioChunks.push(e.data);
        };
        
        mediaRecorder.onstop = () => {
            const audioBlob = new Blob(audioChunks, { type: 'audio/webm' });
            selectedFile = new File([audioBlob], 'recording.webm', { type: 'audio/webm' });
            elements.recordStatus.textContent = 'Recording saved!';
            
            // Switch to audio tab to show file
            switchTab('audio');
            handleFileSelect(selectedFile);
        };
        
        mediaRecorder.start();
        isRecording = true;
        
        elements.recordBtn.classList.add('recording');
        elements.recordBtn.querySelector('.record-text').textContent = 'Stop Recording';
        elements.recordStatus.textContent = 'Recording...';
        
        // Start timer
        recordingSeconds = 0;
        recordingTimer = setInterval(() => {
            recordingSeconds++;
            const mins = Math.floor(recordingSeconds / 60).toString().padStart(2, '0');
            const secs = (recordingSeconds % 60).toString().padStart(2, '0');
            elements.recordTimer.textContent = `${mins}:${secs}`;
        }, 1000);
        
    } catch (err) {
        showToast('Microphone access denied', 'error');
        console.error('Recording error:', err);
    }
}

function stopRecording() {
    if (mediaRecorder && mediaRecorder.state !== 'inactive') {
        mediaRecorder.stop();
        mediaRecorder.stream.getTracks().forEach(track => track.stop());
    }
    
    isRecording = false;
    clearInterval(recordingTimer);
    
    elements.recordBtn.classList.remove('recording');
    elements.recordBtn.querySelector('.record-text').textContent = 'Start Recording';
}

// ============================================
// Process Emergency
// ============================================

elements.processBtn.addEventListener('click', processEmergency);

async function processEmergency() {
    let endpoint, body;
    
    if (currentTab === 'text' || (currentTab === 'audio' && !selectedFile && elements.textInput.value.trim())) {
        // Process text
        const text = elements.textInput.value.trim();
        if (!text) {
            showToast('Please enter emergency text', 'warning');
            return;
        }
        
        endpoint = `${API_BASE}/api/process/text`;
        body = JSON.stringify({ text });
        
    } else if (selectedFile) {
        // Process audio
        endpoint = `${API_BASE}/api/process/audio`;
        body = new FormData();
        body.append('audio', selectedFile);
        
    } else {
        showToast('Please provide audio or text input', 'warning');
        return;
    }
    
    // Show processing status
    setProcessing(true, 'Processing emergency call...');
    
    try {
        const response = await fetch(endpoint, {
            method: 'POST',
            body: body,
            headers: body instanceof FormData ? {} : { 'Content-Type': 'application/json' }
        });
        
        const data = await response.json();
        
        if (data.success) {
            displayResult(data.result);
            showToast('Emergency processed successfully', 'success');
            loadCallHistory();
            loadStatistics();
        } else {
            showToast(data.error || 'Processing failed', 'error');
        }
        
    } catch (err) {
        console.error('Processing error:', err);
        showToast('Failed to process emergency', 'error');
    } finally {
        setProcessing(false);
    }
}

function setProcessing(isProcessing, message = 'Processing...') {
    elements.processBtn.disabled = isProcessing;
    elements.processingStatus.style.display = isProcessing ? 'flex' : 'none';
    elements.statusText.textContent = message;
}

// ============================================
// Display Results
// ============================================

function displayResult(result) {
    const classification = result.classification || {};
    const routing = result.routing || {};
    const summary = result.summary || {};
    
    // Hide no result, show container
    elements.noResult.style.display = 'none';
    elements.resultContainer.style.display = 'block';
    
    // Severity
    const severity = routing.severity_level || 3;
    elements.severityBadge.dataset.severity = severity;
    elements.severityLevel.textContent = severity;
    elements.severityLabel.textContent = routing.severity_label || 'High';
    
    // Category
    elements.categoryValue.textContent = (classification.category || 'Unknown').toUpperCase();
    
    // Confidence
    const confidence = classification.category_confidence || 0;
    elements.confidenceFill.style.width = `${confidence * 100}%`;
    elements.confidenceText.textContent = `${Math.round(confidence * 100)}% confidence`;
    
    // Transcript
    elements.transcriptText.textContent = result.transcription || classification.original_text || 'No transcript available';
    
    // Departments
    const departments = routing.departments || [];
    elements.departments.innerHTML = departments.map(dept => `
        <div class="department-badge ${dept.department_id}">
            ${DEPARTMENT_ICONS[dept.department_id] || '🚨'}
            ${DEPARTMENT_NAMES[dept.department_id] || dept.name}
        </div>
    `).join('');
    
    // Response time
    elements.responseTime.innerHTML = `
        <span class="time-icon">⏱️</span>
        <span class="time-text">Expected response: <strong>${routing.expected_response_time || 'N/A'}</strong></span>
    `;
    
    // Triage ID
    currentTriageId = result.triage_id;
    elements.triageId.textContent = `ID: ${result.triage_id || 'N/A'}`;
}

// ============================================
// Dispatch & New Call Actions
// ============================================

elements.dispatchBtn.addEventListener('click', async () => {
    if (!currentTriageId) return;
    
    try {
        const response = await fetch(`${API_BASE}/api/calls/${currentTriageId}/status`, {
            method: 'PUT',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ status: 'dispatched' })
        });
        
        const data = await response.json();
        
        if (data.success) {
            showToast('Emergency dispatched!', 'success');
            elements.dispatchBtn.textContent = '✓ Dispatched';
            elements.dispatchBtn.disabled = true;
            loadCallHistory();
        } else {
            showToast(data.error || 'Dispatch failed', 'error');
        }
    } catch (err) {
        showToast('Failed to dispatch', 'error');
    }
});

elements.newCallBtn.addEventListener('click', () => {
    // Reset form
    selectedFile = null;
    elements.audioInput.value = '';
    elements.fileInfo.style.display = 'none';
    elements.uploadZone.style.display = 'block';
    elements.textInput.value = '';
    
    // Reset results
    elements.noResult.style.display = 'block';
    elements.resultContainer.style.display = 'none';
    
    // Reset dispatch button
    elements.dispatchBtn.textContent = '📡 Dispatch Now';
    elements.dispatchBtn.disabled = false;
    
    currentTriageId = null;
});

// ============================================
// Call History
// ============================================

async function loadCallHistory() {
    try {
        const status = elements.filterStatus.value;
        const severity = elements.filterSeverity.value;
        
        let url = `${API_BASE}/api/calls?limit=50`;
        if (status) url += `&status=${status}`;
        if (severity) url += `&severity=${severity}`;
        
        const response = await fetch(url);
        const data = await response.json();
        
        if (data.success) {
            renderCallList(data.calls);
        }
    } catch (err) {
        console.error('Failed to load call history:', err);
    }
}

function renderCallList(calls) {
    if (!calls || calls.length === 0) {
        elements.callList.innerHTML = `
            <div class="no-result" style="padding: 2rem;">
                <p>No emergency calls found</p>
            </div>
        `;
        return;
    }
    
    elements.callList.innerHTML = calls.map(call => {
        const severity = call.severity || 3;
        const severityClass = SEVERITY_CLASSES[severity] || 'high';
        const timestamp = new Date(call.timestamp).toLocaleString();
        
        return `
            <div class="call-item" data-severity="${severity}" data-id="${call.triage_id}">
                <div class="call-header">
                    <span class="call-category">${call.category || 'Unknown'}</span>
                    <span class="call-severity ${severityClass}">${call.severity_label || severityClass}</span>
                </div>
                <div class="call-transcript">${call.transcript || 'No transcript'}</div>
                <div class="call-footer">
                    <span class="call-status ${call.status}">${call.status || 'new'}</span>
                    <span class="call-time">${timestamp}</span>
                </div>
            </div>
        `;
    }).join('');
    
    // Add click handlers
    document.querySelectorAll('.call-item').forEach(item => {
        item.addEventListener('click', () => {
            const id = item.dataset.id;
            loadCallDetails(id);
        });
    });
}

async function loadCallDetails(triageId) {
    try {
        const response = await fetch(`${API_BASE}/api/calls/${triageId}`);
        const data = await response.json();
        
        if (data.success && data.call && data.call.full_result) {
            displayResult(data.call.full_result);
        }
    } catch (err) {
        console.error('Failed to load call details:', err);
    }
}

// Filter changes
elements.filterStatus.addEventListener('change', loadCallHistory);
elements.filterSeverity.addEventListener('change', loadCallHistory);
elements.refreshBtn.addEventListener('click', loadCallHistory);

// ============================================
// Statistics
// ============================================

async function loadStatistics() {
    try {
        const response = await fetch(`${API_BASE}/api/stats`);
        const data = await response.json();
        
        if (data.success) {
            const stats = data.statistics;
            elements.totalCalls.textContent = stats.total_calls || 0;
            elements.criticalCalls.textContent = stats.critical_calls || 0;
            elements.todayCalls.textContent = stats.today_calls || 0;
        }
    } catch (err) {
        console.error('Failed to load statistics:', err);
    }
}

// ============================================
// Toast Notifications
// ============================================

function showToast(message, type = 'success') {
    const icons = {
        success: '✅',
        error: '❌',
        warning: '⚠️',
        info: 'ℹ️'
    };
    
    elements.toastIcon.textContent = icons[type] || icons.info;
    elements.toastMessage.textContent = message;
    elements.toast.className = `toast ${type} show`;
    
    setTimeout(() => {
        elements.toast.classList.remove('show');
    }, 3000);
}

// ============================================
// Initialization
// ============================================

document.addEventListener('DOMContentLoaded', () => {
    loadCallHistory();
    loadStatistics();
    
    // Auto-refresh every 30 seconds
    setInterval(() => {
        loadCallHistory();
        loadStatistics();
    }, 30000);
});

// ============================================
// Keyboard Shortcuts
// ============================================

document.addEventListener('keydown', (e) => {
    // Ctrl+Enter to process
    if (e.ctrlKey && e.key === 'Enter') {
        processEmergency();
    }
    
    // Escape to clear
    if (e.key === 'Escape') {
        elements.newCallBtn.click();
    }
});
