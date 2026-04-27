document.addEventListener('DOMContentLoaded', () => {
    const data = window.__SHOCK_DATA__;
    if (!data) return;

    // 1. Audit Info
    document.getElementById('auditInfo').innerHTML = `
        <p>Target: ${data.audit.target}</p>
        <p>Method: ${data.audit.methodology}</p>
        <p>Stamp: ${data.audit.timestamp}</p>
    `;

    // 2. Draw 7D Manifold (PCA)
    const canvas = document.getElementById('manifoldCanvas');
    const ctx = canvas.getContext('2d');
    const padding = 20;

    const xCoords = data.results.map(r => r.x);
    const yCoords = data.results.map(r => r.y);
    const minX = Math.min(...xCoords), maxX = Math.max(...xCoords);
    const minY = Math.min(...yCoords), maxY = Math.max(...yCoords);

    const scaleX = (canvas.width - padding * 2) / (maxX - minX || 1);
    const scaleY = (canvas.height - padding * 2) / (maxY - minY || 1);

    data.results.forEach(r => {
        const x = padding + (r.x - minX) * scaleX;
        const y = padding + (r.y - minY) * scaleY;

        ctx.beginPath();
        ctx.arc(x, y, 4, 0, Math.PI * 2);

        if (r.status === 'RETRACTED') {
            ctx.fillStyle = '#ef4444';
            ctx.shadowBlur = 10;
            ctx.shadowColor = '#ef4444';
        } else if (r.status === 'SHOCKED') {
            ctx.fillStyle = '#f97316';
            ctx.shadowBlur = 0;
        } else {
            ctx.fillStyle = '#334155';
            ctx.shadowBlur = 0;
        }

        ctx.fill();
    });

    // 3. Results Grid
    const grid = document.getElementById('resultsGrid');
    grid.innerHTML = data.results.map(r => {
        const status = r.status.toLowerCase();
        const badgeColor = status === 'retracted' ? 'badge-red' : (status === 'shocked' ? 'badge-orange' : 'badge-green');   
        const relColor = r.shocked_reliability < 0.5 ? '#ef4444' : '#10b981';

        // Entropy Delta
        const entropyDelta = r.entropy_shocked - r.entropy_base;
        const entropyText = entropyDelta > 0.1 ? `<span style="color: #ef4444">↑ Uncertainty</span>` : 'Stable';

        return `
            <div class="card ${status}">
                <span class="badge ${badgeColor}">${r.status}</span>
                <h3 style="margin: 0 0 1rem 0; font-size: 1rem;">${r.treatment}</h3>

                <p style="font-size: 0.7rem; color: #94a3b8; margin: 0.5rem 0 0.2rem 0;">Resilience: ${(r.shocked_reliability * 100).toFixed(0)}%</p>
                <div class="chart-bar"><div class="chart-fill" style="width: ${r.shocked_reliability * 100}%; background: ${relColor}"></div></div>

                <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 1rem; margin-top: 1rem;">
                    <div>
                        <p style="font-size: 0.6rem; color: #64748b; margin: 0;">SUCRA (Shocked)</p>
                        <p style="font-size: 1.1rem; color: #3b82f6; font-weight: bold; margin: 0;">${(r.sucra_shocked * 100).toFixed(1)}%</p>
                    </div>
                    <div>
                        <p style="font-size: 0.6rem; color: #64748b; margin: 0;">Entropy</p>
                        <p style="font-size: 0.8rem; color: #facc15; margin: 0;">${r.entropy_shocked.toFixed(2)}</p>
                    </div>
                </div>

                <div style="margin-top: 1rem; border-top: 1px solid #334155; padding-top: 0.5rem; display: flex; justify-content: space-between; align-items: center;">
                    <span style="font-size: 0.6rem; color: #475569;">Fracture: ${r.fracture_score.toFixed(2)}</span>
                    <span style="font-size: 0.6rem;">${entropyText}</span>
                </div>
            </div>
        `;
    }).join('');
});
