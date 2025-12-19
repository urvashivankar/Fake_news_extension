const API_URL = 'http://localhost:8000';

document.getElementById('analyzeBtn').addEventListener('click', async () => {
    const text = document.getElementById('newsInput').value;
    if (!text) return alert('Please enter some text');

    analyze(text);
});

document.getElementById('currentTabBtn').addEventListener('click', async () => {
    const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });

    // Attempt to get text from the page
    try {
        const results = await chrome.scripting.executeScript({
            target: { tabId: tab.id },
            func: () => {
                // Get page title and first few paragraphs
                const title = document.title;
                const paragraphs = Array.from(document.querySelectorAll('p'))
                    .slice(0, 5)
                    .map(p => p.innerText)
                    .join(' ');
                return title + ' ' + paragraphs;
            }
        });

        const pageText = results[0].result;
        if (pageText) {
            analyze(pageText);
        } else {
            alert('Could not extract text from this page.');
        }
    } catch (err) {
        console.error(err);
        alert('Error accessing page content.');
    }
});

async function analyze(text) {
    const loader = document.getElementById('loader');
    const resultDiv = document.getElementById('result');
    const analyzeBtn = document.getElementById('analyzeBtn');

    loader.classList.remove('hidden');
    resultDiv.classList.add('hidden');
    analyzeBtn.disabled = true;

    try {
        const response = await fetch(`${API_URL}/predict`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ text })
        });

        if (!response.ok) throw new Error('Backend error');

        const data = await response.json();
        displayResult(data);
    } catch (err) {
        console.error(err);
        alert('Could not connect to the detection server. Make sure FastAPI is running.');
    } finally {
        loader.classList.add('hidden');
        analyzeBtn.disabled = false;
    }
}

function displayResult(data) {
    const resultDiv = document.getElementById('result');
    const predictionText = document.getElementById('predictionText');
    const confidenceText = document.getElementById('confidenceText');
    const confidenceFill = document.getElementById('confidenceFill');

    resultDiv.classList.remove('hidden');
    predictionText.innerText = data.prediction;

    // Apply colors
    predictionText.classList.remove('prediction-real', 'prediction-fake');
    if (data.prediction === 'Real') {
        predictionText.classList.add('prediction-real');
    } else {
        predictionText.classList.add('prediction-fake');
    }

    confidenceText.innerText = `${data.confidence}%`;
    confidenceFill.style.width = `${data.confidence}%`;
}
