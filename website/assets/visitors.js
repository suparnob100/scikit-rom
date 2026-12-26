// Visitor count and top three countries, for the docs footer and the game page (element #visitors).
// The total comes from Abacus, which counts each browser once, and the flags from flagcounter.me,
// which counts each IP address once. Only the live site counts. If a service is down, its part is not shown.
(function () {
  if (location.hostname !== "suparnob100.github.io") return;
  var place = document.getElementById("visitors") || document.querySelector(".nav-footer-left");
  if (!place) return;

  var total = document.createElement("span"), count = true;
  (place.querySelector("p") || place).append(total);
  try { count = !localStorage.getItem("skrom-counted"); } catch (e) {}
  fetch("https://abacus.jasoncameron.dev/" + (count ? "hit" : "get") + "/scikit-rom-docs/visitors", { referrerPolicy: "no-referrer" })
    .then(function (r) { if (!r.ok) throw r.status; return r.json(); })
    .then(function (d) {
      if (count) try { localStorage.setItem("skrom-counted", "1"); } catch (e) {}
      total.textContent = (place.id ? "" : " · ") + d.value.toLocaleString("en") + (d.value === 1 ? " visitor" : " visitors");
    }).catch(function () {});

  var row = document.createElement("div"), link = document.createElement("a"), flags = new Image();
  link.href = "https://flagcounter.me/details/kTm"; link.target = "_blank"; link.rel = "noopener";
  flags.alt = "Visitors by country"; flags.referrerPolicy = "no-referrer"; flags.style.cssText = "width:300px;max-width:100%;height:auto;margin-top:6px;border-radius:4px";
  flags.onerror = function () { row.remove(); };
  flags.src = "https://flagcounter.me/kTm";
  link.append(flags); row.append(link); place.append(row);
})();
