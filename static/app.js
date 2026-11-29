let uploadedFile = null;
let busy = false;
let previewUrl = null;
const el = id => document.getElementById(id);

function selectFile(file) {
    if (busy || !file) return;
    uploadedFile = null;
    el('predictBtn').disabled = true;
    el('uploadError').textContent = '';
    el('preview').style.display = 'none';
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    if (!['image/jpeg', 'image/png'].includes(file.type) || !file.size || file.size > 10 * 1024 * 1024) {
        el('uploadError').textContent = 'Choose a nonempty JPEG or PNG no larger than 10 MB.';
        el('fileInput').value = '';
        return;
    }
    uploadedFile = file;
    previewUrl = URL.createObjectURL(file);
    el('preview').src = previewUrl;
    el('preview').style.display = 'block';
    el('predictBtn').disabled = false;
}
function previewImage(event) { selectFile(event.target.files[0]); }
const uploadBox = el('uploadBox');
for (const type of ['dragenter', 'dragover', 'dragleave', 'drop']) {
    uploadBox.addEventListener(type, event => { event.preventDefault(); event.stopPropagation(); });
}
uploadBox.addEventListener('drop', event => selectFile(event.dataTransfer.files[0]));
uploadBox.addEventListener('keydown', event => {
    if (event.key === 'Enter' || event.key === ' ') {
        event.preventDefault();
        if (!busy) el('fileInput').click();
    }
});

async function predict() {
    if (!uploadedFile || busy) return;
    busy = true;
    el('fileInput').disabled = true;
    el('loading').style.display = 'block';
    el('predictBtn').disabled = true;
    el('uploadError').textContent = '';
    const formData = new FormData();
    formData.append('file', uploadedFile);
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 120000);
    try {
        const response = await fetch('/predict', { method: 'POST', body: formData, signal: controller.signal });
        let data;
        try { data = await response.json(); }
        catch { throw new Error('The server returned an invalid response. Please try again later.'); }
        if (!response.ok) throw new Error(data.error || 'Analysis failed. Please try again.');
        if (!Array.isArray(data.predictions) || !data.predictions.length) throw new Error('The server returned no predictions.');
        el('topPrediction').textContent = data.uncertain ? 'Uncertain — try a clearer leaf photo' : data.predictions[0].display_name;
        el('topConfidence').textContent = data.uncertain ? 'No diagnosis' : `${data.predictions[0].confidence}% model score`;
        el('resultMessage').textContent = data.uncertain ? `${data.message} ${data.disclaimer}` : data.message;
        const bars = el('predictionBars');
        bars.replaceChildren();
        data.predictions.forEach((p, i) => {
            const row = document.createElement('div'); row.className = 'bar-item';
            const label = document.createElement('span'); label.className = 'bar-label'; label.textContent = p.display_name;
            const wrap = document.createElement('div'); wrap.className = 'bar-wrap';
            const fill = document.createElement('div'); fill.className = `bar-fill ${['', 'second', 'third'][i] || ''}`;
            fill.style.width = `${Math.max(0, Math.min(100, Number(p.confidence) || 0))}%`;
            const pct = document.createElement('span'); pct.className = 'bar-pct'; pct.textContent = `${p.confidence}%`;
            wrap.append(fill); row.append(label, wrap, pct); bars.append(row);
        });
        el('originalImg').src = 'data:image/jpeg;base64,' + data.original;
        el('gradcamImg').style.display = data.gradcam ? 'block' : 'none';
        if (data.gradcam) el('gradcamImg').src = 'data:image/jpeg;base64,' + data.gradcam;
        else el('gradcamImg').removeAttribute('src');
        el('heatmapMessage').textContent = data.gradcam ? 'Model attention is not a confirmed disease location.' : 'Heatmap unavailable for this result.';
        for (const field of ['symptoms', 'cause', 'treatment', 'prevention']) {
            el(field).textContent = data.disease_info ? data.disease_info[field] : 'No disease-specific advice for an uncertain result. Consult an agricultural expert.';
        }
        el('resultModal').style.display = 'block';
    } catch (error) {
        el('uploadError').textContent = error.name === 'AbortError' ? 'Analysis timed out. Please try again shortly.' : error.message;
    } finally {
        clearTimeout(timer);
        busy = false;
        el('fileInput').disabled = false;
        el('loading').style.display = 'none';
        el('predictBtn').disabled = !uploadedFile;
    }
}
function closeModal() { el('resultModal').style.display = 'none'; }
