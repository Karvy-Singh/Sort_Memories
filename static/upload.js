(function () {
  const workspace = document.getElementById('uploadWorkspace');
  if (!workspace) return;

  const fetchUrl = workspace.dataset.fetchUrl;
  const submitMode = workspace.dataset.submitMode || 'fetch';
  const parentForm = submitMode === 'form' ? workspace.closest('form') : null;
  const dropZone = document.getElementById('dropZone');
  const fileInput = document.getElementById('fileInput');
  const warningEl = document.getElementById('selectionWarning');
  const selectionBar = document.getElementById('selectionBar');
  const countEl = document.getElementById('count');
  const fileList = document.getElementById('fileList');
  const submitBtn = document.getElementById('submitBtn');
  const clearBtn = document.getElementById('clearBtn');
  const statusEl = document.getElementById('status');

  const defaultSubmitLabel = submitBtn.textContent.trim();
  const STATUS_LABELS = {
    ok: 'Added',
    saved: 'Kept',
    no_match: 'Not kept',
    skipped: 'Skipped'
  };

  let selected = [];
  let isBusy = false;

  const isSupportedImage = (file) => /\.(jpe?g|png)$/i.test(file.name);

  function formatBytes(bytes) {
    if (bytes < 1024) return bytes + ' B';
    if (bytes < 1024 * 1024) return Math.round(bytes / 1024) + ' KB';
    return (bytes / (1024 * 1024)).toFixed(1) + ' MB';
  }

  function showWarning(messages) {
    warningEl.replaceChildren();
    if (!messages.length) {
      warningEl.hidden = true;
      return;
    }
    const p = document.createElement('p');
    p.textContent = messages.join(' ');
    warningEl.append(p);
    warningEl.hidden = false;
  }

  function addFiles(fileListInput) {
    if (isBusy) return;
    const unsupported = [];
    const duplicates = [];

    for (const file of fileListInput) {
      if (!isSupportedImage(file)) {
        unsupported.push(file.name || '(unnamed)');
        continue;
      }
      if (selected.some((item) => item.name === file.name && item.size === file.size)) {
        duplicates.push(file.name);
        continue;
      }
      selected.push(file);
    }

    const warnings = [];
    if (unsupported.length) {
      const sample = unsupported.slice(0, 3).join(', ');
      const extra = unsupported.length > 3 ? ` and ${unsupported.length - 3} more` : '';
      warnings.push(`Skipped unsupported file(s): ${sample}${extra}. Only JPG and PNG files are allowed.`);
    }
    if (duplicates.length) {
      const sample = duplicates.slice(0, 3).join(', ');
      const extra = duplicates.length > 3 ? ` and ${duplicates.length - 3} more` : '';
      warnings.push(`Already selected: ${sample}${extra}.`);
    }

    showWarning(warnings);
    render();
  }

  function render() {
    fileList.replaceChildren();

    selected.forEach((file, index) => {
      const li = document.createElement('li');
      li.className = 'file-item';

      const img = document.createElement('img');
      img.alt = '';
      const objectUrl = URL.createObjectURL(file);
      img.src = objectUrl;
      img.onload = () => URL.revokeObjectURL(objectUrl);

      const nameEl = document.createElement('span');
      nameEl.className = 'file-item__name';
      nameEl.textContent = file.name;
      nameEl.title = file.name;

      const sizeEl = document.createElement('span');
      sizeEl.className = 'file-item__size';
      sizeEl.textContent = formatBytes(file.size);

      const removeBtn = document.createElement('button');
      removeBtn.type = 'button';
      removeBtn.className = 'file-remove';
      removeBtn.textContent = '×';
      removeBtn.disabled = isBusy;
      removeBtn.setAttribute('aria-label', 'Remove ' + file.name);
      removeBtn.addEventListener('click', () => {
        selected.splice(index, 1);
        showWarning([]);
        render();
        const remainingBtns = fileList.querySelectorAll('.file-remove');
        if (remainingBtns.length) {
          remainingBtns[Math.min(index, remainingBtns.length - 1)].focus();
        } else {
          fileInput.focus();
        }
      });

      li.append(img, nameEl, sizeEl, removeBtn);
      fileList.append(li);
    });

    const count = selected.length;
    const totalBytes = selected.reduce((sum, f) => sum + f.size, 0);
    selectionBar.hidden = count === 0;
    countEl.textContent = count === 0
      ? ''
      : `${count} ${count === 1 ? 'photo' : 'photos'} selected · ${formatBytes(totalBytes)}`;

    submitBtn.disabled = isBusy || count === 0;
    clearBtn.hidden = count === 0;
    clearBtn.disabled = isBusy;
    fileInput.disabled = isBusy;
    dropZone.classList.toggle('locked', isBusy);
  }

  function clearSelection() {
    selected = [];
    fileInput.value = '';
    render();
  }

  function showWorking(count) {
    statusEl.replaceChildren();
    statusEl.className = 'status-box is-working';
    statusEl.setAttribute('aria-busy', 'true');

    const summary = document.createElement('p');
    summary.className = 'status-summary';
    summary.textContent = `Processing ${count} ${count === 1 ? 'photo' : 'photos'}…`;

    const detail = document.createElement('p');
    detail.className = 'status-detail';
    detail.textContent = 'Detecting faces and checking matches. Please keep this page open.';

    const track = document.createElement('div');
    track.className = 'progress-track';
    track.setAttribute('aria-hidden', 'true');
    const bar = document.createElement('div');
    bar.className = 'progress-bar';
    track.append(bar);

    statusEl.append(summary, detail, track);
  }

  function showResults(data, ok) {
    statusEl.replaceChildren();
    statusEl.setAttribute('aria-busy', 'false');
    statusEl.className = 'status-box ' + (ok ? 'is-ok' : 'is-error');

    const summary = document.createElement('p');
    summary.className = 'status-summary';
    if (!ok) {
      summary.textContent = data.error || 'Something went wrong. Please try again.';
    } else if (data.total !== undefined) {
      summary.textContent = `${data.saved} of ${data.total} ${data.total === 1 ? 'photo' : 'photos'} kept in ${data.folder}`;
    } else {
      summary.textContent = data.saved === 1 ? '1 person saved' : `${data.saved} people saved`;
    }
    statusEl.append(summary);

    if (data.results && data.results.length) {
      const list = document.createElement('ul');
      list.className = 'result-list';

      for (const item of data.results) {
        const li = document.createElement('li');
        li.className = 'result-item';

        const name = document.createElement('span');
        name.className = 'result-name';
        name.textContent = item.name;
        name.title = item.name;

        const tag = document.createElement('span');
        tag.className = 'result-tag ' + item.status;
        tag.textContent = STATUS_LABELS[item.status] || item.status;

        li.append(name, tag);

        if (item.reason) {
          const reason = document.createElement('span');
          reason.className = 'result-reason';
          reason.textContent = item.reason;
          li.append(reason);
        }

        list.append(li);
      }

      statusEl.append(list);
    }

    if (data.next) {
      const actions = document.createElement('div');
      actions.className = 'btn-row';
      const nextLink = document.createElement('a');
      nextLink.className = ok ? 'btn btn-primary' : 'btn btn-secondary';
      nextLink.href = data.next;
      nextLink.textContent = data.next_label || 'Continue';
      actions.append(nextLink);
      statusEl.append(actions);
    }

    statusEl.focus();
  }

  fileInput.addEventListener('change', (event) => {
    addFiles(event.target.files);
    fileInput.value = '';
  });

  clearBtn.addEventListener('click', () => {
    clearSelection();
    showWarning([]);
    statusEl.replaceChildren();
    statusEl.className = 'status-box';
    fileInput.focus();
  });

  dropZone.addEventListener('dragover', (event) => {
    event.preventDefault();
    if (!isBusy) dropZone.classList.add('dragover');
  });

  dropZone.addEventListener('dragleave', (event) => {
    if (!dropZone.contains(event.relatedTarget)) {
      dropZone.classList.remove('dragover');
    }
  });

  dropZone.addEventListener('drop', (event) => {
    event.preventDefault();
    dropZone.classList.remove('dragover');
    addFiles(event.dataTransfer.files);
  });

  if (parentForm) {
    parentForm.addEventListener('formdata', (event) => {
      selected.forEach((file) => event.formData.append('files[]', file));
    });
  } else {
    submitBtn.addEventListener('click', async () => {
      if (!selected.length || isBusy) return;

      const formData = new FormData();
      selected.forEach((file) => formData.append('files[]', file));

      isBusy = true;
      submitBtn.textContent = 'Processing…';
      showWarning([]);
      render();
      showWorking(selected.length);

      try {
        const response = await fetch(fetchUrl, { method: 'POST', body: formData });
        let data;
        try {
          data = await response.json();
        } catch {
          data = { error: 'The server returned an unexpected response. Check the terminal logs for details.' };
        }
        if (response.ok) {
          clearSelection();
        }
        showResults(data, response.ok);
      } catch {
        showResults({ error: 'Could not reach the server. Check that the application is still running.' }, false);
      } finally {
        isBusy = false;
        submitBtn.textContent = defaultSubmitLabel;
        render();
      }
    });
  }
})();
