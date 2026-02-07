// commitlint.config.js — enforce Conventional Commits
// https://www.conventionalcommits.org/
module.exports = {
  extends: ["@commitlint/config-conventional"],
  rules: {
    "type-enum": [
      2,
      "always",
      [
        "feat",     // new feature
        "fix",      // bug fix
        "docs",     // documentation only
        "style",    // formatting, no code change
        "refactor", // neither fix nor feature
        "perf",     // performance improvement
        "test",     // adding/fixing tests
        "build",    // build system / deps
        "ci",       // CI config
        "chore",    // maintenance
        "revert",   // revert a commit
      ],
    ],
    "subject-case": [0],           // don't enforce case
    "body-max-line-length": [0],   // allow long body lines
  },
};
