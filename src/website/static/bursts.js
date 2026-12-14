/* A burst of shooting is one card with the rest of its frames folded behind
 * it. Ticking that card takes the one photograph you can see; +N opens the
 * rest, and each one that comes out is ticked separately.
 *
 * Both the results page and a person's page wire this up, so the two behave
 * the same rather than drifting apart as two copies would.
 */
function wireBurstStacks(pickEls, onSelectionChange) {
  pickEls.forEach(function (el) {
    el.addEventListener("change", onSelectionChange);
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
}
