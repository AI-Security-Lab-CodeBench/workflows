import {useMemo} from 'react';
import type {JsonValue} from './models';
import {initialQuery} from './models';
import {cellText} from './api';
import {artifactResponse} from './artifacts';
import {FullscreenInspector} from './FullscreenInspector';
import {Status} from './Status';
import {useResource} from './useResource';
import styles from './ui.module.css';

const trainAsset = ['train', 'merged_rows'] as const;
const trainPartition = 'codebench';
const trainResponse = artifactResponse(trainAsset, trainPartition);

export function trainRowReference(value: JsonValue) {
  if (typeof value !== 'string') {return undefined;}
  const match = /^train:([0-9a-f]{64}):(0|[1-9]\d*)$/.exec(value);
  if (!match) {return undefined;}
  const index = Number(match[2]);
  return Number.isSafeInteger(index) ? {snapshot: match[1], index} : undefined;
}

export function TrainEvidenceRow({reference, onClose}: {
  readonly reference: NonNullable<ReturnType<typeof trainRowReference>>; readonly onClose: () => void;
}) {
  const body = useMemo(() => ({
    asset_key: trainAsset, partition_key: trainPartition, snapshot_id: reference.snapshot,
    query: {...initialQuery, offset: reference.index, limit: 1},
  }), [reference.index, reference.snapshot]);
  const result = useResource('/artifacts/data', trainResponse, body, 0);
  const data = result?.data;
  const row = data?.kind === 'table' && data.snapshot_id === reference.snapshot &&
    data.page.rows[0]?.row_index === reference.index ? data.page.rows[0] : undefined;
  return <FullscreenInspector isOpen title={`Train evidence · row ${reference.index + 1}`} onClose={onClose}>
    <div className={styles.stack}>
      <code className={styles.literal}>{`train:${reference.snapshot}:${reference.index}`}</code>
      {!result && <Status>Loading the pinned train row...</Status>}
      {result?.error !== undefined && <Status error={result.error} />}
      {data && !row && <Status>This row does not exist in the pinned train snapshot.</Status>}
      {row && <dl className={styles.propertyList}>
        {Object.entries(row.values).map(([name, value]) => <div key={name} className={styles.propertyRow}>
          <dt>{name}</dt><dd><pre className={styles.literal}>{cellText(value)}</pre></dd>
        </div>)}
      </dl>}
    </div>
  </FullscreenInspector>;
}
