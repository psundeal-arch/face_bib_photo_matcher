/* Picking photographs and asking the server to pack them into a ZIP.
 *
 * The results page and a person's page used to carry two byte-identical
 * copies of this, which is how a fix lands on one page and not the other.
 */

function handleThumbnailError(img) {
  img.style.display = "none";
  var parent = img.parentElement;
  if (!parent) return;
  var fallback = parent.querySelector(".thumb-fallback");
  if (fallback) {
    fallback.hidden = false;
  }
}

/* A thumbnail can fail while this file is still on its way from the server,
 * and that failure is not waiting around to be handled. Sweep once the page
 * has settled so no photograph is left as a blank square. */
window.addEventListener("load", function () {
  document.querySelectorAll(".thumb-image").forEach(function (img) {
    if (img.complete && img.naturalWidth === 0) {
      handleThumbnailError(img);
    }
  });
});

/* What the server needs to fetch a photograph and name it in the archive --
 * and nothing else. The page's own record of a photograph carries the face
 * box, the preview link, when it was taken: a third of a megabyte for a
 * person with 457 photographs, two thirds for a search with 727, and past
 * half a megabyte the form never arrived at all. */
function zipRequestItem(item) {
  return { image_name: item.image_name, download_url: item.download_url };
}

async function pollZipJob(statusUrl, downloadUrl, statusEl, buttonEl) {
  while (true) {
    const res = await fetch(statusUrl, {
      method: "GET",
      headers: { Accept: "application/json" },
      cache: "no-store",
    });
    if (!res.ok) {
      const text = await res.text();
      throw new Error(text || "Failed to check ZIP status");
    }
    const data = await res.json();
    const processed = Number(data.processed || 0);
    const total = Number(data.total || 0);
    const downloaded = Number(data.downloaded || 0);
    const failed = Number(data.failed || 0);

    if (data.status === "completed") {
      statusEl.textContent = `ZIP ready. Downloaded ${downloaded}/${total} photos.`;
      statusEl.classList.remove("is-error");
      window.location.href = downloadUrl;
      buttonEl.disabled = false;
      return;
    }

    if (data.status === "failed") {
      statusEl.textContent = data.error || "ZIP build failed.";
      statusEl.classList.add("is-error");
      buttonEl.disabled = false;
      return;
    }

    statusEl.textContent = `Preparing ZIP... ${processed}/${total} processed (${downloaded} success, ${failed} failed).`;
    statusEl.classList.remove("is-error");
    await new Promise((resolve) => setTimeout(resolve, 1400));
  }
}

/* Whatever went wrong, say it in a sentence. A refusal from the server is a
 * page of HTML, and putting that on the screen told somebody waiting for
 * their photographs to read a doctype out loud. */
async function zipStartFailure(res) {
  if (res.status === 413) {
    return "Too many photographs to ask for at once. Pick fewer and try again.";
  }
  var body = "";
  try {
    body = (await res.text()).trim();
  } catch (_err) {
    body = "";
  }
  if (body.startsWith("{")) {
    try {
      var parsed = JSON.parse(body);
      if (parsed && parsed.error) {
        return String(parsed.error);
      }
    } catch (_err) {
      /* fall through to the plain message */
    }
  } else if (body && body[0] !== "<" && body.length <= 200) {
    return body;
  }
  return "The server could not start the ZIP (" + res.status + ").";
}

(function bindAsyncZipDownload() {
  var form = document.getElementById("downloadAllForm");
  var buttonEl = document.getElementById("downloadAllBtn");
  var statusEl = document.getElementById("zipJobStatus");
  var selectionSummaryEl = document.getElementById("selectionSummary");
  var matchImagesJsonEl = document.getElementById("matchImagesJson");
  var selectAllEl = document.getElementById("selectAllPhotos");
  var pickEls = Array.from(document.querySelectorAll(".thumb-select-checkbox"));
  if (
    !form ||
    !buttonEl ||
    !statusEl ||
    !selectionSummaryEl ||
    !matchImagesJsonEl ||
    !selectAllEl ||
    pickEls.length === 0
  ) {
    return;
  }

  function refreshSelectAllState() {
    var checkedCount = pickEls.filter(function (el) {
      return el.checked;
    }).length;
    selectAllEl.checked = checkedCount === pickEls.length;
    selectAllEl.indeterminate = checkedCount > 0 && checkedCount < pickEls.length;
    selectionSummaryEl.textContent = "Selected: " + checkedCount + " / " + pickEls.length;
  }

  wireBurstStacks(pickEls, refreshSelectAllState);

  selectAllEl.addEventListener("change", function () {
    var checked = selectAllEl.checked;
    pickEls.forEach(function (el) {
      el.checked = checked;
    });
    selectAllEl.indeterminate = false;
    refreshSelectAllState();
  });

  refreshSelectAllState();

  form.addEventListener("submit", async function (event) {
    event.preventDefault();

    var allItems;
    try {
      allItems = JSON.parse(matchImagesJsonEl.value);
    } catch (_err) {
      statusEl.textContent = "Invalid photo list in page payload.";
      statusEl.classList.add("is-error");
      return;
    }

    var selectedItems = pickEls
      .filter(function (el) {
        return el.checked;
      })
      .map(function (el) {
        var idx = Number(el.getAttribute("data-photo-index"));
        return allItems[idx];
      })
      .filter(function (item) {
        return !!item;
      })
      .map(zipRequestItem);

    if (selectedItems.length === 0) {
      statusEl.textContent = "Please select at least one photo.";
      statusEl.classList.add("is-error");
      return;
    }

    buttonEl.disabled = true;
    statusEl.textContent = "Starting ZIP job for " + selectedItems.length + " selected photos...";
    statusEl.classList.remove("is-error");

    try {
      var startUrl = form.getAttribute("data-start-action") || "download-zip/start";
      // Built from nothing, not from the form: the form's hidden field holds
      // every photograph on the page, and the picked ones are the ask.
      var formData = new FormData();
      formData.set("match_images_json", JSON.stringify(selectedItems));
      var startRes = await fetch(startUrl, {
        method: "POST",
        body: formData,
        headers: { Accept: "application/json" },
      });
      if (!startRes.ok) {
        throw new Error(await zipStartFailure(startRes));
      }

      var payload = await startRes.json();
      if (!payload.job_id) {
        throw new Error("ZIP job id missing in server response");
      }

      var statusUrl = startUrl.replace(/\/start$/, "/status/" + encodeURIComponent(payload.job_id));
      var downloadUrl = startUrl.replace(/\/start$/, "/file/" + encodeURIComponent(payload.job_id));
      await pollZipJob(statusUrl, downloadUrl, statusEl, buttonEl);
    } catch (err) {
      statusEl.textContent = "ZIP start failed: " + (err && err.message ? err.message : String(err));
      statusEl.classList.add("is-error");
      buttonEl.disabled = false;
    }
  });
})();
