(function () {
  "use strict";

  const authToggle = document.getElementById("auth-enabled");
  const authFields = document.getElementById("auth-fields");
  if (authToggle && authFields) {
    const update = () => {
      authFields.style.opacity = authToggle.checked ? "1" : "0.45";
      authFields.style.pointerEvents = authToggle.checked ? "auto" : "none";
    };
    authToggle.addEventListener("change", update);
    update();
  }

  const panel = document.getElementById("scan-panel");
  if (!panel || panel.dataset.status !== "running") return;

  const scanId = panel.dataset.scanId;
  const statusEl = document.getElementById("scan-status");
  const progressEl = document.getElementById("scan-progress");
  const percentEl = document.getElementById("scan-percent");
  const messageEl = document.getElementById("scan-message");

  const poll = async () => {
    try {
      const response = await fetch(`/api/scans/${encodeURIComponent(scanId)}`, {
        headers: { "Accept": "application/json" }
      });
      if (!response.ok) return;
      const data = await response.json();
      statusEl.textContent = data.status;
      statusEl.className = `badge ${data.status}`;
      progressEl.style.width = `${data.progress}%`;
      percentEl.textContent = `${data.progress}%`;
      messageEl.textContent = data.message;
      if (data.status !== "running") window.location.reload();
    } catch (error) {
      console.warn("ShieldScan progress poll failed", error);
    }
  };

  setInterval(poll, 1500);
  poll();
})();
