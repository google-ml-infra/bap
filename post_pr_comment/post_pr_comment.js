// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

'use strict';

const fs = require('fs');

const MAX_COMMENT_LENGTH = 65536;
const MAX_HISTORY_ENTRIES = 25;
const COMMENTS_PER_PAGE = 100;
const MAX_FALLBACK_PAGES = 100;
const HISTORY_START = '<!-- HISTORY_LIST_START -->';
const HISTORY_END = '<!-- HISTORY_LIST_END -->';
const TRUNCATION_NOTICE =
  "\n\n---\n_Benchmark report truncated to fit GitHub's 65,536-character comment limit. See the workflow job summary or uploaded artifacts for the full report._";

/**
 * Slices a string to at most maxLen UTF-16 code units without leaving a lone
 * trailing high surrogate from a split multi-byte character (e.g., emojis).
 *
 * @param {string} str
 * @param {number} maxLen
 * @returns {string}
 */
function sliceSurrogateSafe(str, maxLen) {
  if (!str || maxLen <= 0) {
    return '';
  }
  if (str.length <= maxLen) {
    return str;
  }
  let end = maxLen;
  const lastCode = str.charCodeAt(end - 1);
  if (lastCode >= 0xd800 && lastCode <= 0xdbff) {
    end -= 1;
  }
  return str.slice(0, end);
}

/**
 * Reads and normalizes the benchmark report markdown from disk.
 *
 * @param {string} reportPath
 * @returns {string}
 */
function readReportContent(reportPath) {
  try {
    if (!fs.existsSync(reportPath)) {
      console.log(`Report file not found at: ${reportPath}`);
      return '_Benchmark report file not found._';
    }
    const rawReport = fs.readFileSync(reportPath, 'utf8');
    if (rawReport.trim().length === 0) {
      console.log(`Report file is empty at: ${reportPath}`);
      return '_Benchmark report is empty._';
    }
    return rawReport.trimEnd();
  } catch (error) {
    console.error('Error reading report:', error);
    return '_Error reading benchmark report content._';
  }
}

/**
 * Fetches all comments on an issue/PR using Octokit pagination, with a safe
 * manual pagination fallback if github.paginate is unavailable (e.g., in mocks).
 *
 * @param {Object} github
 * @param {string} owner
 * @param {string} repo
 * @param {number} issueNumber
 * @returns {Promise<Array<Object>>}
 */
async function listAllComments(github, owner, repo, issueNumber) {
  const params = {
    owner,
    repo,
    issue_number: issueNumber,
    per_page: COMMENTS_PER_PAGE,
  };

  if (typeof github.paginate === 'function') {
    const result = await github.paginate(github.rest.issues.listComments, params);
    if (Array.isArray(result)) {
      return result;
    }
    if (result && Array.isArray(result.data)) {
      return result.data;
    }
    return [];
  }

  const allComments = [];
  const seenIds = new Set();
  for (let page = 1; page <= MAX_FALLBACK_PAGES; page += 1) {
    const response = await github.rest.issues.listComments({
      ...params,
      page,
    });
    const pageComments = Array.isArray(response)
      ? response
      : Array.isArray(response?.data)
        ? response.data
        : [];
    if (pageComments.length === 0) {
      break;
    }

    let addedNew = false;
    for (const comment of pageComments) {
      const commentId = comment?.id;
      if (commentId != null) {
        if (seenIds.has(commentId)) {
          continue;
        }
        seenIds.add(commentId);
      }
      allComments.push(comment);
      addedNew = true;
    }

    if (!addedNew || pageComments.length < COMMENTS_PER_PAGE) {
      break;
    }
    if (page === MAX_FALLBACK_PAGES) {
      console.warn(
        `Reached fallback pagination limit (${MAX_FALLBACK_PAGES} pages) listing comments for ${owner}/${repo}#${issueNumber}.`
      );
    }
  }
  return allComments;
}

/**
 * Extracts prior run history entries between HISTORY_START and HISTORY_END.
 *
 * @param {string|null|undefined} commentBody
 * @returns {Array<string>}
 */
function extractPreviousRuns(commentBody) {
  if (typeof commentBody !== 'string') {
    return [];
  }
  const startIdx = commentBody.indexOf(HISTORY_START);
  if (startIdx === -1) {
    return [];
  }
  const contentStart = startIdx + HISTORY_START.length;
  const endIdx = commentBody.indexOf(HISTORY_END, contentStart);
  if (endIdx === -1) {
    return [];
  }
  return commentBody
    .slice(contentStart, endIdx)
    .split('\n')
    .map((line) => line.trim())
    .filter((line) => line.length > 0);
}

/**
 * Formats the collapsible Run History section.
 *
 * @param {Array<string>} retainedRuns
 * @param {boolean} wasHistoryTruncated
 * @returns {string}
 */
function buildHistorySection(retainedRuns, wasHistoryTruncated) {
  const historyLines = retainedRuns.join('\n');
  const combinedHistory = historyLines
    ? `${HISTORY_START}\n${historyLines}\n${HISTORY_END}`
    : `${HISTORY_START}\n${HISTORY_END}`;
  const runLabel = retainedRuns.length === 1 ? '1 run' : `${retainedRuns.length} runs`;
  const truncationNote = wasHistoryTruncated
    ? `\n\n_History capped at the most recent ${runLabel}._`
    : '';

  return [
    '<details>',
    '<summary><strong>Run History</strong></summary>',
    '',
    combinedHistory + truncationNote,
    '</details>',
  ].join('\n');
}

/**
 * Slices a string to at most maxLen UTF-16 code units, preferring a newline
 * boundary when the input exceeds maxLen without discarding more than half
 * of the budget.
 *
 * @param {string} str
 * @param {number} maxLen
 * @returns {string}
 */
function sliceAtLineBoundary(str, maxLen) {
  let sliced = sliceSurrogateSafe(str, maxLen);
  if (str.length > maxLen) {
    const lastNewline = sliced.lastIndexOf('\n');
    if (lastNewline > 0 && lastNewline >= Math.floor(maxLen * 0.5)) {
      sliced = sliced.slice(0, lastNewline).replace(/\r$/, '');
    }
  }
  return sliced;
}

/**
 * Truncates reportContent so the returned string fits within maxLength UTF-16
 * code units, preferring line boundaries and closing any unclosed code fences.
 *
 * @param {string} reportContent
 * @param {number} maxLength
 * @returns {string}
 */
function truncateReportContent(reportContent, maxLength) {
  if (maxLength <= 0) {
    return '';
  }
  if (reportContent.length <= maxLength) {
    return reportContent;
  }
  if (maxLength <= TRUNCATION_NOTICE.length) {
    return sliceSurrogateSafe(TRUNCATION_NOTICE.trimStart(), maxLength);
  }

  const contentBudget = maxLength - TRUNCATION_NOTICE.length;
  let sliced = sliceAtLineBoundary(reportContent, contentBudget);

  const fenceClose = '\n```';
  const fenceMatches = sliced.match(/^[ \t]*```/gm);
  if (fenceMatches && fenceMatches.length % 2 === 1 && contentBudget > fenceClose.length) {
    const fencedBudget = contentBudget - fenceClose.length;
    if (sliced.length > fencedBudget) {
      sliced = sliceAtLineBoundary(sliced, fencedBudget);
    }
    const recheck = sliced.match(/^[ \t]*```/gm);
    if (recheck && recheck.length % 2 === 1) {
      sliced += fenceClose;
    }
  }

  return sliced.length > 0
    ? `${sliced}${TRUNCATION_NOTICE}`
    : TRUNCATION_NOTICE.trimStart();
}

/**
 * Assembles the full PR comment body guaranteed not to exceed MAX_COMMENT_LENGTH.
 *
 * @param {Object} params
 * @param {string} params.mainMarker
 * @param {string} params.timestamp
 * @param {string} params.reportContent
 * @param {Array<string>} params.allRuns
 * @returns {string}
 */
function buildCommentBody({ mainMarker, timestamp, reportContent, allRuns }) {
  const header = `${mainMarker}\n**Last Updated:** ${timestamp}\n\n`;
  let retainedRuns = allRuns.slice(0, MAX_HISTORY_ENTRIES);
  let wasHistoryTruncated = allRuns.length > MAX_HISTORY_ENTRIES;
  let footer = `\n\n${buildHistorySection(retainedRuns, wasHistoryTruncated)}`;

  while (
    retainedRuns.length > 1 &&
    header.length + footer.length + TRUNCATION_NOTICE.length > MAX_COMMENT_LENGTH
  ) {
    retainedRuns = retainedRuns.slice(0, -1);
    wasHistoryTruncated = true;
    footer = `\n\n${buildHistorySection(retainedRuns, wasHistoryTruncated)}`;
  }

  const availableForReport = MAX_COMMENT_LENGTH - header.length - footer.length;
  const fittedReport = truncateReportContent(reportContent, availableForReport);
  let commentBody = `${header}${fittedReport}${footer}`;
  if (commentBody.length > MAX_COMMENT_LENGTH) {
    commentBody = sliceSurrogateSafe(commentBody, MAX_COMMENT_LENGTH);
  }
  return commentBody;
}

/**
 * Posts or updates benchmark reports on PRs using a "sticky" comment to avoid clutter.
 * It also appends the current run to a persistent history log within the comment for audit tracking.
 *
 * @param {Object} params
 * @param {Object} params.github - GitHub octokit client instance.
 * @param {Object} params.context - GitHub Actions workflow execution context.
 * @param {string} params.reportPath - Path to the benchmark markdown report to post.
 * @param {string} params.commentMarker - Unique string used in HTML comment marker to namespace sticky comments.
 */
module.exports = async ({ github, context, reportPath, commentMarker } = {}) => {
  if (typeof reportPath !== 'string' || reportPath.trim().length === 0) {
    throw new Error('reportPath is required.');
  }
  if (typeof commentMarker !== 'string' || commentMarker.trim().length === 0) {
    throw new Error('commentMarker is required.');
  }
  if (!github?.rest?.issues) {
    throw new Error('github.rest.issues client is required.');
  }

  const owner = context?.repo?.owner;
  const repo = context?.repo?.repo;
  if (!owner || !repo) {
    throw new Error('context.repo.owner and context.repo.repo are required.');
  }

  const rawIssueNumber = context?.issue?.number;
  const issueNumber =
    typeof rawIssueNumber === 'number' ||
    (typeof rawIssueNumber === 'string' && rawIssueNumber.trim().length > 0)
      ? Number(rawIssueNumber)
      : NaN;
  if (!Number.isInteger(issueNumber) || issueNumber <= 0) {
    throw new Error(
      'context.issue.number must be a positive integer (cannot determine PR or issue number from workflow context).'
    );
  }

  const reportContent = readReportContent(reportPath);

  const safeMarker = commentMarker.replace(/-->/g, '—>');
  const mainMarker = `<!-- BAP: ${safeMarker} -->`;

  const envServerUrl =
    typeof process !== 'undefined' ? process.env?.GITHUB_SERVER_URL : undefined;
  const serverUrl = (
    context.serverUrl ||
    envServerUrl ||
    'https://github.com'
  ).replace(/\/+$/, '');
  const timestamp = `${new Date().toISOString().substring(0, 19).replace('T', ' ')} UTC`;
  const hasRunId =
    context.runId !== undefined &&
    context.runId !== null &&
    String(context.runId).trim() !== '';
  const newRunEntry = hasRunId
    ? `* [Run ${context.runId}](${serverUrl}/${owner}/${repo}/actions/runs/${context.runId}) - ${timestamp}`
    : `* Run (unknown) - ${timestamp}`;

  let comments;
  try {
    comments = await listAllComments(github, owner, repo, issueNumber);
  } catch (error) {
    console.error(
      `Failed to list comments for ${owner}/${repo}#${issueNumber}:`,
      error
    );
    throw error;
  }

  const existingComment = comments.find(
    (c) =>
      c?.id != null &&
      typeof c?.body === 'string' &&
      c.body.includes(mainMarker)
  );
  const previousRuns = existingComment ? extractPreviousRuns(existingComment.body) : [];
  const allRuns = [newRunEntry, ...previousRuns];

  const commentBody = buildCommentBody({
    mainMarker,
    timestamp,
    reportContent,
    allRuns,
  });

  try {
    if (existingComment) {
      console.log(
        `Updating existing comment ${existingComment.id} (${commentBody.length} chars).`
      );
      await github.rest.issues.updateComment({
        owner,
        repo,
        comment_id: existingComment.id,
        body: commentBody,
      });
    } else {
      console.log(`Creating new comment (${commentBody.length} chars).`);
      await github.rest.issues.createComment({
        owner,
        repo,
        issue_number: issueNumber,
        body: commentBody,
      });
    }
  } catch (error) {
    console.error(
      `Failed to ${
        existingComment ? `update comment ${existingComment.id}` : 'create comment'
      } on ${owner}/${repo}#${issueNumber} (body length: ${commentBody.length}):`,
      error
    );
    throw error;
  }
};
