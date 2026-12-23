(function () {
    const workspace = document.getElementById('uploadWorkspace');
    if (!workspace) return;

    const dropZone = document.getElementById('dropZone');
    const fileInput = document.getElementById('fileInput');
    const warningEl = document.getElementById('selectionWarning');
    const fileList = document.getElementById('fileList');
    const countEl = document.getElementById('count');
    const submitBtn = document.getElementById('submitBtn');
    const clearBtn = document.getElementById('clearBtn');
    const statusEl = document.getElementById('status');

    const fetchUrl = workspace.dataset.fetchUrl || '/upload';
    const isLocked = workspace.dataset.locked === 'true';
    const submitMode = workspace.dataset.submitMode || 'fetch';
    const parentForm = submitMode === 'form' ? workspace.closest('form') : null;
    const actionLabel = submitBtn.textContent.trim();

    const LABELS = {
        ok: 'Added',
        saved: 'Kept',
        no_match: 'Not kept',
        skipped: 'Skipped'
    };

    let selected = [];
    let isBusy = false;

    if (isLocked) {
        fileInput.disabled = true;
        dropZone.classList.add('locked');
    }

    const isImage = (file) => /\.(jpe?g|png)$/i.test(file.name);

    function formatBytes(bytes) {
        if (bytes < 1024) return bytes + ' B';
        if (bytes < 1024 * 1024) return Math.round(bytes / 1024) + ' KB';
        return (bytes / (1024 * 1024)).toFixed(1) + ' MB';
    }

    function showWarning(messages) {
        if (!warningEl) return;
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

    function addFiles(list) {
        if (isLocked || isBusy) return;
        const unsupported = [];
        const duplicates = [];

        for (const file of list) {
            if (!isImage(file)) {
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
            const stamp = document.createElement('div');
            stamp.className = 'stamp';

            const img = document.createElement('img');
            img.alt = '';
            const objectUrl = URL.createObjectURL(file);
            img.src = objectUrl;
            img.onload = () => URL.revokeObjectURL(objectUrl);

            const cap = document.createElement('span');
            cap.className = 'cap';
            cap.textContent = file.name;
            cap.title = `${file.name} (${formatBytes(file.size)})`;
            stamp.append(img, cap);

            const removeBtn = document.createElement('button');
            removeBtn.type = 'button';
            removeBtn.className = 'remove';
            removeBtn.textContent = '×';
            removeBtn.disabled = isBusy;
            removeBtn.setAttribute('aria-label', 'Remove ' + file.name);
            removeBtn.addEventListener('click', () => {
                selected.splice(index, 1);
                showWarning([]);
                render();
                const remaining = fileList.querySelectorAll('.remove');
                if (remaining.length) {
                    remaining[Math.min(index, remaining.length - 1)].focus();
                } else {
                    fileInput.focus();
                }
            });

            li.append(stamp, removeBtn);
            fileList.append(li);
        });

        const count = selected.length;
        const totalBytes = selected.reduce((sum, file) => sum + file.size, 0);
        countEl.hidden = count === 0;
        countEl.textContent = count === 0
            ? ''
            : `${count} ${count === 1 ? 'photo' : 'photos'} selected · ${formatBytes(totalBytes)}`;

        submitBtn.disabled = isLocked || isBusy || count === 0;
        clearBtn.hidden = count === 0;
        clearBtn.disabled = isBusy;
        fileInput.disabled = isLocked || isBusy;
        dropZone.classList.toggle('locked', isLocked || isBusy);
    }

    function reset() {
        selected = [];
        fileInput.value = '';
        render();
    }

    function showWorking(count) {
        statusEl.replaceChildren();
        statusEl.className = 'is-working';
        statusEl.setAttribute('aria-busy', 'true');

        const summary = document.createElement('p');
        summary.className = 'summary';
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
        statusEl.className = ok ? '' : 'is-error';

        const summary = document.createElement('p');
        summary.className = 'summary' + (ok ? '' : ' error');
        if (!ok) {
            summary.textContent = data.error || 'Something went wrong. Try again.';
        } else if (data.total !== undefined) {
            summary.textContent = `${data.saved} of ${data.total} ${data.total === 1 ? 'photo' : 'photos'} kept in ${data.folder}`;
        } else {
            summary.textContent = data.saved === 1 ? '1 person saved' : `${data.saved} people saved`;
        }
        statusEl.append(summary);

        if (data.results && data.results.length) {
            const ul = document.createElement('ul');
            ul.className = 'results';
            for (const item of data.results) {
                const li = document.createElement('li');
                const name = document.createElement('span');
                name.className = 'name';
                name.textContent = item.name;
                name.title = item.name;

                const tag = document.createElement('span');
                tag.className = 'tag ' + item.status;
                tag.textContent = LABELS[item.status] || item.status;
                li.append(name, tag);

                if (item.reason) {
                    const why = document.createElement('span');
                    why.className = 'reason';
                    why.textContent = item.reason;
                    li.append(why);
                }
                ul.append(li);
            }
            statusEl.append(ul);
        }

        if (data.next) {
            const link = document.createElement('a');
            link.className = 'next';
            link.href = data.next;
            link.textContent = data.next_label || 'Continue';
            statusEl.append(link);
        } else if (ok && data.saved > 0) {
            const link = document.createElement('a');
            link.className = 'next';
            link.href = '/results';
            link.textContent = 'View Matched Results';
            statusEl.append(link);
        }

        statusEl.focus();
    }

    fileInput.addEventListener('change', (event) => {
        addFiles(event.target.files);
        fileInput.value = '';
    });

    clearBtn.addEventListener('click', () => {
        reset();
        showWarning([]);
        statusEl.replaceChildren();
        statusEl.className = '';
        fileInput.focus();
    });

    dropZone.addEventListener('dragover', (event) => {
        event.preventDefault();
        if (!isLocked && !isBusy) dropZone.classList.add('dragover');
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

            const options = document.getElementById('matchOptions');
            const formData = options ? new FormData(options) : new FormData();
            if (options && !formData.has('people')) {
                showResults({ error: 'Select at least one person.' }, false);
                return;
            }
            selected.forEach((file) => formData.append('files[]', file));

            isBusy = true;
            submitBtn.textContent = 'Working…';
            showWarning([]);
            render();
            showWorking(selected.length);

            try {
                const response = await fetch(fetchUrl, { method: 'POST', body: formData });
                let data;
                try {
                    data = await response.json();
                } catch {
                    data = { error: 'The server sent an unexpected reply. Check the terminal for details.' };
                }
                if (response.ok) {
                    reset();
                }
                showResults(data, response.ok);
            } catch {
                showResults({ error: 'Could not reach the server. Check that it is running.' }, false);
            } finally {
                isBusy = false;
                submitBtn.textContent = actionLabel;
                render();
            }
        });
    }
})();
