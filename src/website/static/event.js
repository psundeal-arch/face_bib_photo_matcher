/* The event gallery: an endless grid of tiles, and a viewer over it.
 *
 * Every tile is a real link to `event?...&item=<id>`, so the grid works with
 * no JavaScript at all and a viewer can be shared or bookmarked. What this
 * file adds is not having to reload the page to look at the next photograph.
 */
(function () {
  "use strict";

  var grid = document.getElementById("mediaGrid");
  var sentinel = document.getElementById("gridSentinel");
  var status = document.getElementById("gridStatus");
  var box = document.getElementById("lightbox");
  if (!grid || !box) return;

  var raceLabel = grid.dataset.raceLabel || "";
  var show = grid.dataset.show === "videos" ? "videos" : "photos";
  var nextAfter = grid.dataset.nextAfter || "";
  var loading = false;
  var exhausted = !nextAfter;

  var image = document.getElementById("lightboxImage");
  var player = document.getElementById("lightboxPlayer");
  var nameEl = document.getElementById("lightboxName");
  var whereEl = document.getElementById("lightboxWhere");
  var peopleEl = document.getElementById("lightboxPeople");
  var bibsEl = document.getElementById("lightboxBibs");
  var downloadEl = document.getElementById("lightboxDownload");
  var prevEl = document.getElementById("lightboxPrev");
  var nextEl = document.getElementById("lightboxNext");
  var closeEl = document.getElementById("lightboxClose");
  var openId = null;
  var detailToken = 0;

  function raceQuery() {
    return "race_label=" + encodeURIComponent(raceLabel);
  }

  /* The switch above the grid is part of every link and every request: a
   * shared video link must open among the videos, not among the photographs. */
  function viewQuery() {
    return raceQuery() + (show === "videos" ? "&show=videos" : "");
  }

  function itemUrl(id) {
    return "event?" + viewQuery() + "&item=" + encodeURIComponent(id);
  }

  function tileFor(id) {
    return grid.querySelector('.media-cell[data-id="' + String(id) + '"]');
  }

  /* ---- the grid ------------------------------------------------------ */

  function clock(ms) {
    var total = Math.floor((ms || 0) / 1000);
    if (total <= 0) return "";
    var hours = Math.floor(total / 3600);
    var minutes = Math.floor((total % 3600) / 60);
    var seconds = total % 60;
    var pad = function (n) { return n < 10 ? "0" + n : String(n); };
    return hours ? hours + ":" + pad(minutes) + ":" + pad(seconds) : minutes + ":" + pad(seconds);
  }

  function buildTile(photo) {
    var isVideo = photo.kind === "video";
    var cell = document.createElement("a");
    cell.className = isVideo ? "media-cell media-cell-video" : "media-cell";
    cell.href = itemUrl(photo.photo_id);
    cell.dataset.id = photo.photo_id;
    cell.dataset.name = photo.label || photo.image_name || "";
    cell.dataset.kind = photo.kind || "image";
    cell.dataset.preview = photo.preview_url || "";
    cell.dataset.download = photo.download_url || "";
    cell.dataset.player = photo.player_url || "";
    cell.setAttribute("aria-label", (isVideo ? "Play " : "Open ") + (photo.label || "photo"));

    var img = document.createElement("img");
    img.className = "media-thumb";
    img.src = photo.thumb_url || photo.preview_url || "";
    img.alt = photo.label || "";
    img.loading = "lazy";
    img.decoding = "async";
    cell.appendChild(img);

    if (isVideo) {
      var play = document.createElement("span");
      play.className = "media-play";
      play.setAttribute("aria-hidden", "true");
      play.textContent = "\u25B6";
      cell.appendChild(play);
      var length = clock(photo.duration_ms);
      if (length) {
        var label = document.createElement("span");
        label.className = "media-length";
        label.textContent = length;
        cell.appendChild(label);
      }
    } else if (photo.face_count) {
      var badge = document.createElement("span");
      badge.className = "media-badge";
      badge.title = photo.face_count + " faces found";
      badge.textContent = "\u{1F464} " + photo.face_count;
      cell.appendChild(badge);
    }
    return cell;
  }

  function loadMore() {
    if (loading || exhausted) return Promise.resolve();
    loading = true;
    if (status) status.textContent = "Loading more photos…";
    var url = "api/event/photos?" + viewQuery() + "&after=" + encodeURIComponent(nextAfter);
    return fetch(url, { headers: { Accept: "application/json" }, cache: "no-store" })
      .then(function (res) {
        if (!res.ok) throw new Error("the index did not answer (" + res.status + ")");
        return res.json();
      })
      .then(function (data) {
        var photos = (data && data.photos) || [];
        var fragment = document.createDocumentFragment();
        photos.forEach(function (photo) {
          fragment.appendChild(buildTile(photo));
        });
        grid.appendChild(fragment);
        nextAfter = data && data.next_after ? String(data.next_after) : "";
        grid.dataset.nextAfter = nextAfter;
        exhausted = !nextAfter;
        if (status) status.textContent = exhausted ? "That is every photo." : "";
      })
      .catch(function (err) {
        if (status) status.textContent = "Could not load more: " + err.message;
        exhausted = true; // stop hammering a source that is refusing us
      })
      .then(function () {
        loading = false;
      });
  }

  /* While a scan is running the album grows under the visitor. Ask for what
   * has arrived since the last tile rather than reloading the page. */
  function watchForNewPhotos() {
    if (grid.dataset.scanning !== "1") return;
    window.setInterval(function () {
      if (loading || !exhausted) return; // the scroll is still catching up
      var last = grid.lastElementChild;
      if (!last || !last.dataset.id) return;
      var url = "api/event/photos?" + viewQuery() + "&after=" + encodeURIComponent(last.dataset.id);
      fetch(url, { headers: { Accept: "application/json" }, cache: "no-store" })
        .then(function (res) { return res.ok ? res.json() : null; })
        .then(function (data) {
          var photos = (data && data.photos) || [];
          if (!photos.length) return;
          var fragment = document.createDocumentFragment();
          photos.forEach(function (photo) { fragment.appendChild(buildTile(photo)); });
          grid.appendChild(fragment);
          if (data.next_after) {
            nextAfter = String(data.next_after);
            grid.dataset.nextAfter = nextAfter;
            exhausted = false;
          }
          if (status) {
            status.textContent = photos.length + " more just finished scanning.";
          }
        })
        .catch(function () { /* the next tick will try again */ });
    }, 30000);
  }

  watchForNewPhotos();

  if (sentinel && "IntersectionObserver" in window) {
    // 600px ahead of the scroll, so the next page is usually already there.
    var observer = new IntersectionObserver(
      function (entries) {
        if (entries.some(function (e) { return e.isIntersecting; })) loadMore();
      },
      { rootMargin: "600px 0px" }
    );
    observer.observe(sentinel);
  }

  /* ---- the viewer ---------------------------------------------------- */

  function clearChildren(node) {
    while (node && node.firstChild) node.removeChild(node.firstChild);
  }

  function setNav(el, id) {
    if (!el) return;
    if (id) {
      el.href = itemUrl(id);
      el.dataset.id = String(id);
      el.hidden = false;
    } else {
      el.removeAttribute("href");
      delete el.dataset.id;
      el.hidden = true;
    }
  }

  function renderDetail(detail) {
    if (whereEl) {
      var parts = [];
      if (detail.album_title) parts.push(detail.album_title);
      if (detail.position) parts.push(detail.position + " of " + (grid.dataset.total || detail.position));
      whereEl.textContent = parts.join(" · ");
    }
    if (bibsEl) {
      bibsEl.textContent = detail.bibs && detail.bibs.length
        ? "Numbers read: " + detail.bibs.join(", ")
        : "";
    }
    if (peopleEl) {
      clearChildren(peopleEl);
      if (detail.persons && detail.persons.length) {
        var title = document.createElement("p");
        title.className = "lightbox-people-title";
        title.textContent = "People in this photo";
        peopleEl.appendChild(title);

        var row = document.createElement("div");
        row.className = "lightbox-people-row";
        detail.persons.forEach(function (person) {
          var link = document.createElement("a");
          link.className = "lightbox-person";
          link.href = "person?" + raceQuery() + "&pid=" + encodeURIComponent(person.pid);
          link.title = person.photo_count + " photos of this person";
          var face = document.createElement("img");
          // Google's CDN crops to a face from the URL; for every other host
          // we crop it ourselves. Asking our own route for a photograph the
          // CDN handles gets nothing back, which is how these came up empty.
          face.src = person.face_url ||
            ("face-crop?" + raceQuery() + "&pid=" + encodeURIComponent(person.pid));
          face.alt = "A person in this photo";
          face.loading = "lazy";
          var count = document.createElement("span");
          count.textContent = person.photo_count;
          link.appendChild(face);
          link.appendChild(count);
          row.appendChild(link);
        });
        peopleEl.appendChild(row);
      }
    }
    setNav(prevEl, detail.prev_id);
    setNav(nextEl, detail.next_id);
  }

  function fetchDetail(id) {
    var token = ++detailToken;
    var url = "api/event/photo?" + raceQuery() + "&id=" + encodeURIComponent(id);
    fetch(url, { headers: { Accept: "application/json" }, cache: "no-store" })
      .then(function (res) { return res.ok ? res.json() : null; })
      .then(function (detail) {
        if (detail && token === detailToken && String(openId) === String(id)) {
          renderDetail(detail);
        }
      })
      .catch(function () { /* the photo still shows; only its people are missing */ });
  }

  function openTile(tile, push) {
    if (!tile) return;
    openId = tile.dataset.id;
    var isVideo = tile.dataset.kind === "video";
    // Drive plays in a frame; Google Photos does not, so that video shows its
    // poster here and plays where it lives.
    var playsHere = isVideo && !!tile.dataset.player;
    if (image) {
      if (playsHere) {
        image.hidden = true;
        image.removeAttribute("src");
      } else {
        image.hidden = false;
        image.src = tile.dataset.preview || "";
        image.alt = tile.dataset.name || "";
      }
    }
    if (player) {
      // Dropping the src stops a video that is still playing when the viewer
      // moves on; leaving it would keep the sound going behind the next photo.
      if (playsHere) {
        player.hidden = false;
        player.src = tile.dataset.player;
      } else {
        player.hidden = true;
        player.removeAttribute("src");
      }
    }
    if (downloadEl) {
      downloadEl.textContent = isVideo
        ? "\u2197 Open this video at its source"
        : "\u21E9 Download the original";
    }
    if (nameEl) nameEl.textContent = tile.dataset.name || "";
    if (whereEl) whereEl.textContent = "";
    if (bibsEl) bibsEl.textContent = "";
    if (peopleEl) clearChildren(peopleEl);
    if (downloadEl) downloadEl.href = tile.dataset.download || "";

    // Neighbours from the grid itself, so the arrows work before the detail
    // request comes back.
    setNav(prevEl, tile.previousElementSibling && tile.previousElementSibling.dataset.id);
    setNav(nextEl, tile.nextElementSibling && tile.nextElementSibling.dataset.id);

    box.hidden = false;
    document.body.classList.add("is-lightboxed");
    if (push && window.history && window.history.pushState) {
      window.history.pushState({ item: openId }, "", itemUrl(openId));
    }
    fetchDetail(openId);
  }

  function openById(id, push) {
    var tile = tileFor(id);
    if (tile) {
      openTile(tile, push);
      return;
    }
    // Not in the grid yet: let the server render it rather than guess.
    window.location.href = itemUrl(id);
  }

  function close(push) {
    box.hidden = true;
    openId = null;
    document.body.classList.remove("is-lightboxed");
    if (image) image.removeAttribute("src");
    if (player) {
      player.hidden = true;
      player.removeAttribute("src"); // stops playback
    }
    if (push && window.history && window.history.pushState) {
      window.history.pushState({}, "", "event?" + viewQuery());
    }
  }

  function step(el) {
    if (!el || el.hidden || !el.dataset.id) return;
    var id = el.dataset.id;
    if (tileFor(id)) {
      openById(id, true);
    } else if (!exhausted) {
      loadMore().then(function () { openById(id, true); });
    } else {
      window.location.href = itemUrl(id);
    }
  }

  grid.addEventListener("click", function (event) {
    var tile = event.target.closest ? event.target.closest(".media-cell") : null;
    if (!tile || event.metaKey || event.ctrlKey || event.shiftKey || event.button !== 0) return;
    event.preventDefault();
    openTile(tile, true);
  });

  box.addEventListener("click", function (event) {
    if (event.target.dataset && event.target.dataset.close) {
      event.preventDefault();
      close(true);
    }
  });

  if (closeEl) {
    closeEl.addEventListener("click", function () { close(true); });
  }
  [prevEl, nextEl].forEach(function (el) {
    if (!el) return;
    el.addEventListener("click", function (event) {
      if (event.metaKey || event.ctrlKey || event.shiftKey) return;
      event.preventDefault();
      step(el);
    });
  });

  document.addEventListener("keydown", function (event) {
    if (box.hidden) return;
    if (event.key === "Escape") close(true);
    else if (event.key === "ArrowLeft") step(prevEl);
    else if (event.key === "ArrowRight") step(nextEl);
  });

  window.addEventListener("popstate", function () {
    var item = new URLSearchParams(window.location.search).get("item");
    if (item) openById(item, false);
    else if (!box.hidden) close(false);
  });

  // A deep link arrives with the viewer already rendered; keep its id so the
  // arrows and the history behave the same as a click.
  if (!box.hidden) {
    var deepLink = new URLSearchParams(window.location.search).get("item");
    if (deepLink) {
      openId = deepLink;
      document.body.classList.add("is-lightboxed");
    }
  }
})();
