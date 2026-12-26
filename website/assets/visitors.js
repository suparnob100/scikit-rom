// Visitor count and top three countries, for the docs footer and the game page (element #visitors).
// The total comes from Abacus and the flags from Flag Counter. Both count a browser once a day,
// and only on the live site. If a service is down, its part is simply not shown.
(function () {
  if (location.hostname !== "suparnob100.github.io") return;
  var place = document.getElementById("visitors") || document.querySelector(".nav-footer-left");
  if (!place) return;

  var total = document.createElement("span"), last = 0, day = 864e5;
  (place.querySelector("p") || place).append(total);
  try { last = +localStorage.getItem("skrom-counted") || 0; } catch (e) {}
  var count = Date.now() - last > day;
  fetch("https://abacus.jasoncameron.dev/" + (count ? "hit" : "get") + "/scikit-rom-docs/visitors", { referrerPolicy: "no-referrer" })
    .then(function (r) { if (!r.ok) throw r.status; return r.json(); })
    .then(function (d) {
      if (count) try { localStorage.setItem("skrom-counted", Date.now()); } catch (e) {}
      total.textContent = (place.id ? "" : " · ") + d.value.toLocaleString("en") + (d.value === 1 ? " visitor" : " visitors");
    }).catch(function () {});

  var link = document.createElement("a"), flags = new Image();
  link.href = "https://info.flagcounter.com/cWKm"; link.target = "_blank"; link.rel = "noopener";
  link.style.cssText = "display:table;margin-top:6px";
  flags.alt = "Visitors by country"; flags.referrerPolicy = "no-referrer"; flags.style.cssText = "display:block;border-radius:4px";
  flags.onerror = function () { link.remove(); };
  flags.src = "https://s05.flagcounter.com/count/cWKm/bg_FFFFFF/txt_000000/border_FFFFFF/columns_3/maxflags_3/viewers_3/labels_1/pageviews_0/flags_0/percent_0/";
  link.append(flags); place.append(link);
})();
