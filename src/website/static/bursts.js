/* A burst of shooting is one card with the rest of its frames folded behind
 * it. Ticking that card takes the one photograph you can see; taking the
 * whole burst is its own tick, so thirty files never arrive because somebody
 * ticked one picture.
 *
 * Both the results page and a person's page wire this up, so the two behave
 * the same rather than drifting apart as two copies would.
 */
function wireBurstStacks(pickEls, onSelectionChange) {
  var pickByMoment = {};
  pickEls.forEach(function (el) {
    var moment = el.getAttribute("data-moment");
    if (moment === null) return;
    (pickByMoment[moment] = pickByMoment[moment] || []).push(el);
  });

  var burstEls = Array.from(document.querySelectorAll(".thumb-burst-all"));

  function refreshBurstState(moment) {
    var burst = burstEls.filter(function (el) {
      return el.getAttribute("data-moment") === moment;
    })[0];
    if (!burst) return;
    var frames = pickByMoment[moment] || [];
    var picked = frames.filter(function (el) {
      return el.checked;
    }).length;
    burst.checked = frames.length > 0 && picked === frames.length;
    burst.indeterminate = picked > 0 && picked < frames.length;
  }

  function refreshAll() {
    Object.keys(pickByMoment).forEach(refreshBurstState);
  }

  burstEls.forEach(function (burst) {
    burst.addEventListener("change", function () {
      var moment = burst.getAttribute("data-moment");
      (pickByMoment[moment] || []).forEach(function (el) {
        el.checked = burst.checked;
      });
      burst.indeterminate = false;
      onSelectionChange();
    });
  });

  pickEls.forEach(function (el) {
    el.addEventListener("change", function () {
      refreshBurstState(el.getAttribute("data-moment"));
      onSelectionChange();
    });
  });

  function setMomentOpen(moment, open) {
    document
      .querySelectorAll('.thumb-card-extra[data-moment="' + moment + '"]')
      .forEach(function (card) {
        card.hidden = !open;
      });
  }

  document.querySelectorAll("[data-open-moment]").forEach(function (badge) {
    badge.addEventListener("click", function () {
      var moment = badge.getAttribute("data-open-moment");
      var first = document.querySelector(
        '.thumb-card-extra[data-moment="' + moment + '"]'
      );
      setMomentOpen(moment, first ? first.hidden : true);
    });
  });

  var showEveryFrameEl = document.getElementById("showEveryFrame");
  if (showEveryFrameEl) {
    showEveryFrameEl.addEventListener("change", function () {
      document.querySelectorAll(".thumb-card-extra").forEach(function (card) {
        card.hidden = !showEveryFrameEl.checked;
      });
    });
  }

  // On arrival a stack has its one shown frame ticked and the rest not, so
  // its "Pick all" reads as partly picked rather than as empty.
  refreshAll();
  return { refreshAll: refreshAll };
}
