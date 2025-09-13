// 웹소켓 연결
let ws = null;
let performanceChart = null;
let meetingStartTime = null;
let durationInterval = null;

// DOM 요소
const elements = {
    // 연결 상태
    connectionStatus: document.getElementById('connection-status'),
    
    // 회의 설정
    meetingForm: document.getElementById('meeting-form'),
    startButton: document.getElementById('start-meeting'),
    stopButton: document.getElementById('stop-meeting'),
    
    // 섹션
    meetingSetup: document.getElementById('meeting-setup'),
    meetingMonitor: document.getElementById('meeting-monitor'),
    meetingSummary: document.getElementById('meeting-summary'),
    
    // 회의 정보
    meetingTopic: document.getElementById('meeting-topic'),
    meetingParticipants: document.getElementById('meeting-participants'),
    meetingStartTime: document.getElementById('meeting-start-time'),
    meetingDuration: document.getElementById('meeting-duration'),
    
    // 현재 상태
    currentSpeaker: document.getElementById('current-speaker'),
    evaluationCount: document.getElementById('evaluation-count'),
    avgTopicRelevance: document.getElementById('avg-topic-relevance'),
    avgNovelty: document.getElementById('avg-novelty'),
    
    // 통계
    speakerStats: document.getElementById('speaker-stats'),
    evaluationResults: document.getElementById('evaluation-results'),
    
    // 요약
    summaryText: document.getElementById('summary-text'),
    keyPoints: document.getElementById('key-points'),
    actionItems: document.getElementById('action-items'),
    speakerSummaries: document.getElementById('speaker-summaries'),
    
    // 알림
    toast: document.getElementById('toast'),
    toastMessage: document.getElementById('toast-message'),
};

// 웹소켓 연결 설정
function connectWebSocket() {
    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const wsUrl = `${protocol}//${window.location.host}/ws/meeting`;
    
    ws = new WebSocket(wsUrl);
    
    ws.onopen = () => {
        elements.connectionStatus.innerHTML = `
            <i class="fas fa-circle text-green-500"></i>
            <span class="ml-1">연결됨</span>
        `;
        showToast('서버에 연결되었습니다.');
    };
    
    ws.onclose = () => {
        elements.connectionStatus.innerHTML = `
            <i class="fas fa-circle text-red-500"></i>
            <span class="ml-1">연결 끊김</span>
        `;
        showToast('서버 연결이 끊어졌습니다. 재연결을 시도합니다...');
        setTimeout(connectWebSocket, 3000);
    };
    
    ws.onerror = (error) => {
        console.error('WebSocket error:', error);
        showToast('연결 오류가 발생했습니다.');
    };
    
    ws.onmessage = (event) => {
        const data = JSON.parse(event.data);
        handleWebSocketMessage(data);
    };
}

// 웹소켓 메시지 처리
function handleWebSocketMessage(data) {
    switch (data.type) {
        case 'status':
            updateMeetingStatus(data.data);
            break;
        case 'evaluation':
            addEvaluationResult(data.data);
            break;
        case 'error':
            showToast(data.data.message);
            break;
    }
}

// 회의 상태 업데이트
function updateMeetingStatus(status) {
    if (status.status === 'inactive') {
        resetUI();
        return;
    }
    
    // 현재 화자 업데이트
    elements.currentSpeaker.textContent = status.current_speaker 
        ? `화자 ${status.current_speaker}` 
        : '-';
    
    // 평가 수 업데이트
    elements.evaluationCount.textContent = status.evaluation_count;
    
    // 화자 통계 업데이트
    updateSpeakerStats(status.speaker_stats);
    
    // 성능 차트 업데이트
    updatePerformanceChart(status.speaker_stats);
}

// 화자 통계 업데이트
function updateSpeakerStats(stats) {
    elements.speakerStats.innerHTML = '';
    
    Object.entries(stats).forEach(([speakerId, data]) => {
        const card = document.createElement('div');
        card.className = `speaker-card rounded-lg shadow-lg p-4 ${
            parseInt(speakerId) === parseInt(elements.currentSpeaker.textContent.split(' ')[1])
                ? 'active-speaker'
                : ''
        }`;
        
        card.innerHTML = `
            <h4 class="text-lg font-semibold mb-2">화자 ${speakerId}</h4>
            <div class="space-y-2">
                <p>
                    <span class="font-medium">주제 일치성:</span>
                    <span class="text-green-600">${data.avg_topic_relevance.toFixed(1)}/10</span>
                </p>
                <p>
                    <span class="font-medium">신규성:</span>
                    <span class="text-blue-600">${data.avg_novelty.toFixed(1)}/10</span>
                </p>
                <p>
                    <span class="font-medium">기여도:</span>
                    <span class="text-purple-600">${(data.contribution_ratio * 100).toFixed(1)}%</span>
                </p>
            </div>
        `;
        
        elements.speakerStats.appendChild(card);
    });
}

// 성능 차트 업데이트
function updatePerformanceChart(stats) {
    if (!performanceChart) {
        const ctx = document.getElementById('performance-chart').getContext('2d');
        performanceChart = new Chart(ctx, {
            type: 'line',
            data: {
                labels: [],
                datasets: [
                    {
                        label: '평균 주제 일치성',
                        data: [],
                        borderColor: '#10B981',
                        tension: 0.4,
                    },
                    {
                        label: '평균 신규성',
                        data: [],
                        borderColor: '#3B82F6',
                        tension: 0.4,
                    },
                ],
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                scales: {
                    y: {
                        beginAtZero: true,
                        max: 10,
                    },
                },
            },
        });
    }
    
    // 데이터 업데이트
    const now = new Date().toLocaleTimeString();
    const avgTopicRelevance = Object.values(stats).reduce(
        (sum, data) => sum + data.avg_topic_relevance, 0
    ) / Object.keys(stats).length;
    const avgNovelty = Object.values(stats).reduce(
        (sum, data) => sum + data.avg_novelty, 0
    ) / Object.keys(stats).length;
    
    performanceChart.data.labels.push(now);
    performanceChart.data.datasets[0].data.push(avgTopicRelevance);
    performanceChart.data.datasets[1].data.push(avgNovelty);
    
    // 최대 20개 데이터 포인트 유지
    if (performanceChart.data.labels.length > 20) {
        performanceChart.data.labels.shift();
        performanceChart.data.datasets.forEach(dataset => dataset.data.shift());
    }
    
    performanceChart.update();
    
    // 평균값 업데이트
    elements.avgTopicRelevance.textContent = avgTopicRelevance.toFixed(1);
    elements.avgNovelty.textContent = avgNovelty.toFixed(1);
}

// 평가 결과 추가
function addEvaluationResult(result) {
    const resultElement = document.createElement('div');
    resultElement.className = 'p-4 bg-white rounded-lg shadow';
    
    resultElement.innerHTML = `
        <div class="flex justify-between items-start mb-2">
            <div>
                <span class="font-medium">화자 ${result.speaker_id}</span>
                <span class="text-gray-500 text-sm ml-2">
                    ${new Date(result.timestamp).toLocaleTimeString()}
                </span>
            </div>
            <div class="flex space-x-2">
                <span class="px-2 py-1 bg-green-100 text-green-800 rounded text-sm">
                    주제 일치성: ${result.topic_relevance.toFixed(1)}
                </span>
                <span class="px-2 py-1 bg-blue-100 text-blue-800 rounded text-sm">
                    신규성: ${result.novelty.toFixed(1)}
                </span>
            </div>
        </div>
        <p class="text-gray-700">${result.text}</p>
    `;
    
    elements.evaluationResults.insertBefore(resultElement, elements.evaluationResults.firstChild);
}

// 회의 시작
async function startMeeting() {
    const formData = new FormData(elements.meetingForm);
    const data = {
        topic: formData.get('topic'),
        num_participants: parseInt(formData.get('num_participants')),
        output_dir: formData.get('output_dir') || undefined,
    };
    
    try {
        const response = await fetch('/api/meeting/start', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify(data),
        });
        
        if (!response.ok) {
            throw new Error(await response.text());
        }
        
        // UI 업데이트
        elements.meetingSetup.classList.add('hidden');
        elements.meetingMonitor.classList.remove('hidden');
        elements.meetingSummary.classList.add('hidden');
        
        elements.startButton.disabled = true;
        elements.stopButton.disabled = false;
        
        // 회의 정보 설정
        elements.meetingTopic.textContent = data.topic;
        elements.meetingParticipants.textContent = data.num_participants;
        meetingStartTime = new Date();
        elements.meetingStartTime.textContent = meetingStartTime.toLocaleString();
        
        // 경과 시간 업데이트 시작
        startDurationTimer();
        
        showToast('회의가 시작되었습니다.');
        
    } catch (error) {
        showToast(`회의 시작 실패: ${error.message}`);
    }
}

// 회의 종료
async function stopMeeting() {
    try {
        const response = await fetch('/api/meeting/stop', {
            method: 'POST',
        });
        
        if (!response.ok) {
            throw new Error(await response.text());
        }
        
        // UI 업데이트
        elements.meetingMonitor.classList.add('hidden');
        elements.meetingSummary.classList.remove('hidden');
        
        elements.startButton.disabled = false;
        elements.stopButton.disabled = true;
        
        // 경과 시간 업데이트 중지
        stopDurationTimer();
        
        // 요약 데이터 가져오기
        const summaryResponse = await fetch('/api/meeting/summary');
        if (summaryResponse.ok) {
            const summary = await summaryResponse.json();
            updateSummary(summary);
        }
        
        showToast('회의가 종료되었습니다.');
        
    } catch (error) {
        showToast(`회의 종료 실패: ${error.message}`);
    }
}

// 요약 업데이트
function updateSummary(summary) {
    elements.summaryText.textContent = summary.summary;
    
    elements.keyPoints.innerHTML = summary.key_points
        .map(point => `<li>${point}</li>`)
        .join('');
    
    elements.actionItems.innerHTML = summary.action_items
        .map(item => `<li>${item}</li>`)
        .join('');
    
    elements.speakerSummaries.innerHTML = Object.entries(summary.speaker_summaries)
        .map(([speakerId, data]) => `
            <div class="p-4 bg-white rounded-lg shadow">
                <h4 class="text-lg font-semibold mb-2">화자 ${speakerId}</h4>
                <p class="text-gray-700 mb-2">${data.summary}</p>
                <div class="space-y-2">
                    <div>
                        <h5 class="font-medium text-green-600">강점</h5>
                        <ul class="list-disc list-inside text-gray-700">
                            ${data.strengths.map(s => `<li>${s}</li>`).join('')}
                        </ul>
                    </div>
                    <div>
                        <h5 class="font-medium text-blue-600">개선 제안</h5>
                        <ul class="list-disc list-inside text-gray-700">
                            ${data.suggestions.map(s => `<li>${s}</li>`).join('')}
                        </ul>
                    </div>
                </div>
            </div>
        `)
        .join('');
}

// 경과 시간 타이머
function startDurationTimer() {
    durationInterval = setInterval(() => {
        const duration = new Date() - meetingStartTime;
        const hours = Math.floor(duration / 3600000);
        const minutes = Math.floor((duration % 3600000) / 60000);
        const seconds = Math.floor((duration % 60000) / 1000);
        
        elements.meetingDuration.textContent = 
            `${hours.toString().padStart(2, '0')}:${
                minutes.toString().padStart(2, '0')}:${
                seconds.toString().padStart(2, '0')}`;
    }, 1000);
}

function stopDurationTimer() {
    if (durationInterval) {
        clearInterval(durationInterval);
        durationInterval = null;
    }
}

// UI 초기화
function resetUI() {
    elements.meetingSetup.classList.remove('hidden');
    elements.meetingMonitor.classList.add('hidden');
    elements.meetingSummary.classList.add('hidden');
    
    elements.startButton.disabled = false;
    elements.stopButton.disabled = true;
    
    elements.meetingForm.reset();
    elements.evaluationResults.innerHTML = '';
    elements.speakerStats.innerHTML = '';
    
    if (performanceChart) {
        performanceChart.destroy();
        performanceChart = null;
    }
    
    stopDurationTimer();
    meetingStartTime = null;
}

// 알림 표시
function showToast(message) {
    elements.toastMessage.textContent = message;
    elements.toast.classList.remove('translate-y-full');
    
    setTimeout(() => {
        elements.toast.classList.add('translate-y-full');
    }, 3000);
}

// 이벤트 리스너 설정
function setupEventListeners() {
    elements.startButton.addEventListener('click', startMeeting);
    elements.stopButton.addEventListener('click', stopMeeting);
    
    // 테마 토글
    document.getElementById('theme-toggle').addEventListener('click', () => {
        document.documentElement.classList.toggle('dark');
        const icon = document.querySelector('#theme-toggle i');
        icon.classList.toggle('fa-moon');
        icon.classList.toggle('fa-sun');
    });
}

// 초기화
function init() {
    setupEventListeners();
    connectWebSocket();
}

// 페이지 로드 시 초기화
document.addEventListener('DOMContentLoaded', init); 