$("#showPassword").prop('checked', false);
function showPass() {
  var pass_show = document.getElementById("srp_password");
  pass_show.type = pass_show.type === "password" ? "text" : "password";
}

var timeSecond = 0, lockTimer = null;
function showLock(waitTime, wrongCount) {
  timeSecond = waitTime;
  $("#lockmsg").removeClass("hide");
  clearInterval(lockTimer);
  lockTimer = setInterval(function () {
    timeSecond--;
    $("#lockmsg").text("Troppi tentativi errati (" + wrongCount + "). Riprova tra " + timeSecond + " secondi.");
    if (timeSecond <= 0) { clearInterval(lockTimer); $("#lockmsg").addClass("hide"); }
  }, 1000);
}

function error_message(err) {
  if (err && err.waitTime > 0) showLock(err.waitTime, err.wrongCount);
  else $("#erroruserpass").removeClass("hide");
}

$("#sign-me-in").on("click", function () {
  $("#erroruserpass").addClass("hide");
  var user = $("#srp_username").val(), pass = $("#srp_password").val();
  if (userNames.indexOf(user) >= 0 && legacySalts) {
    // legacy accounts: the password was stored as SHA-1(salt + hex(pass)); not used when legacySalts is empty
    pass = tch.sha1hex(legacySalts + tch.hexstr(pass));
  }
  var srp = new SRP();
  srp.success = function () { window.location = "/"; };
  srp.error = function (err) { error_message(err); };
  srp.identify("/authenticate", user, pass);
});
